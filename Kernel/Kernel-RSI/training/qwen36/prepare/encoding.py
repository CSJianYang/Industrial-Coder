"""Use the pinned official Qwen template and mark field-level loss spans."""
import bisect
import hashlib
import json
from pathlib import Path
import re
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

MODEL = None
MARK = '\ue000DEEPSWE_SFT_98d530f1'
PATTERN = re.compile(re.escape(MARK) + r'([RC][01]:[0-9]+|E)\ue001')
REDACTED_PATH = '[REDACTED_PATH]'


def initialize(model=None):
    global MODEL, TOKENIZER, BASE, TRACKED
    if model is not None:
        MODEL = Path(model)
    if MODEL is None:
        config = Path(__file__).resolve().parents[1] / 'train-config.json'
        MODEL = Path(json.loads(config.read_text())['model'])
    TOKENIZER = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters['tojson'] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    env.globals['begin'] = lambda field, index, mask: MARK + field + str(int(not mask)) + ':' + str(index) + '\ue001'
    env.globals['end'] = lambda: MARK + 'E\ue001'
    env.globals['span'] = lambda text, field, index, mask: env.globals['begin'](field, index, mask) + text + env.globals['end']()
    source = (MODEL / 'chat_template.jinja').read_text()
    BASE = env.from_string(source)
    old = "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}"
    new = "{{- '<|im_start|>' + message.role + '\\n' + span('<think>\\n' + reasoning_content + '\\n</think>\\n\\n', 'R', loop.index0, message.reasoning_content_mask|default(false)) + span(content, 'C', loop.index0, message.content_mask|default(false)) }}"
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = "{{- '<|im_start|>' + message.role + '\\n' + content }}"
    new = "{{- '<|im_start|>' + message.role + '\\n' + span(content, 'C', loop.index0, message.content_mask|default(false)) }}"
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = '{%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}'
    assert source.count(old) == 1
    source = source.replace(old, "{{- begin('C', loop.index0, message.content_mask|default(false)) }}" + old)
    old = "{{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}"
    new = "{{- end() }}{{- span('<|im_end|>', 'C', loop.index0, message.content_mask|default(false)) + '\\n' }}\n    {%- elif message.role == \"tool\" %}"
    assert source.count(old) == 1
    source = source.replace(old, new)
    TRACKED = env.from_string(source)


def canonical(row):
    messages = []
    mapping = {}
    for m in row['messages']:
        for call in m.get('tool_calls') or []:
            if isinstance(call.get('id'), str):
                mapping.setdefault(call['id'], 'call_' + str(len(mapping)))
    for m in row['messages']:
        v = {k: val for k, val in m.items() if k != 'signature'}
        assert v['role'] in ('system', 'user', 'assistant', 'tool')
        if isinstance(v.get('content'), list):
            assert all(isinstance(x, dict) and x.get('type') == 'text' for x in v['content'])
            v['content'] = ''.join(x['text'] for x in v['content'])
        assert v.get('content') is None or isinstance(v.get('content'), str)
        if v['role'] == 'assistant':
            for field in ('content', 'reasoning_content'):
                v.setdefault(field, None)
                v.setdefault(field + '_mask', False)
                assert type(v[field + '_mask']) is bool
        if 'tool_call_id' in v:
            v['tool_call_id'] = mapping.get(v['tool_call_id'], v['tool_call_id'])
        if v.get('tool_calls'):
            calls = []
            for call in v['tool_calls']:
                function = dict(call['function'])
                if isinstance(function.get('arguments'), str):
                    function['arguments'] = json.loads(function['arguments'])
                assert isinstance(function.get('arguments', {}), dict)
                value = dict(call, function=function)
                if 'id' in value:
                    value['id'] = mapping[value['id']]
                calls.append(value)
            v['tool_calls'] = calls
        messages.append(v)
    result = dict(messages=messages, tools=row.get('tools', []))
    if row.get('mask_redacted_paths') or row.get('metadata', {}).get('assistant_alignment') == 'rollout_events':
        result['mask_redacted_paths'] = True
    return result


def payload_hash(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def render(row):
    kwargs = dict(messages=row['messages'], tools=row.get('tools', []), preserve_thinking=True,
                  enable_thinking=True, add_generation_prompt=False, add_vision_id=False)
    original = BASE.render(**kwargs)
    assert MARK not in original
    instrumented = TRACKED.render(**kwargs)
    parts, flags, active = [], [], None
    last = 0
    masked_fields = 0
    for match in PATTERN.finditer(instrumented):
        text = instrumented[last:match.start()]
        if (active and active.startswith('C1:') and row.get('mask_redacted_paths')
                and REDACTED_PATH in text):
            # Preserve the placeholder in context while excluding it from the
            # assistant targets. Reasoning spans keep their existing loss mask.
            for index, part in enumerate(text.split(REDACTED_PATH)):
                if index:
                    parts.append(REDACTED_PATH)
                    flags.append(False)
                    masked_fields += 1
                if part:
                    parts.append(part)
                    flags.append(True)
        elif text:
            parts.append(text)
            flags.append(active is not None and active[1] == '1')
        tag = match.group(1)
        if tag == 'E':
            assert active is not None
            active = None
        else:
            assert active is None
            active = tag
            field = 'reasoning_content_mask' if tag[0] == 'R' else 'content_mask'
            index = int(tag.split(':')[1])
            assert (tag[1] == '0') == row['messages'][index].get(field, False)
            masked_fields += tag[1] == '0'
        last = match.end()
    assert active is None
    if instrumented[last:]:
        parts.append(instrumented[last:])
        flags.append(False)
    assert ''.join(parts) == original, 'Instrumented rendering changed official template output'
    return original, parts, flags, masked_fields


def encode_reference(row):
    text, parts, flags, masked_fields = render(row)
    value = TOKENIZER.encode(text, add_special_tokens=False)
    bounds = [0]
    for part in parts:
        bounds.append(bounds[-1] + len(part))
    labels = []
    boundary_masked = 0
    for token, (lo, hi) in zip(value.ids, value.offsets):
        assert hi > lo
        first = bisect.bisect_right(bounds, lo) - 1
        last = bisect.bisect_right(bounds, hi - 1) - 1
        covered = flags[first:last+1]
        allowed = all(covered)
        boundary_masked += any(covered) and not allowed
        labels.append(token if allowed else -100)
    assert labels[0] == -100 and labels[-1] == -100
    assert any(y != -100 for y in labels), 'No supervised tokens'
    assert all(y == -100 or x == y for x, y in zip(value.ids, labels))
    return value.ids, labels, dict(boundary_tokens_conservatively_masked=boundary_masked,
                                   masked_field_spans=masked_fields)


def encode(row):
    text,parts,flags,masked_fields=render(row)
    value=TOKENIZER.encode(text,add_special_tokens=False)
    ids=value.ids
    offsets=value.offsets
    starts=[lo for lo,hi in offsets]
    ends=[hi for lo,hi in offsets]
    assert starts==sorted(starts) and ends==sorted(ends)
    assert all(hi>lo for lo,hi in offsets)
    intervals=[]
    thinking_intervals=[]
    position=0
    for part,flag in zip(parts,flags):
        end=position+len(part)
        if flag and part.startswith('<think>\n') and part.endswith('\n</think>\n\n'):
            thinking_intervals.append((position,end))
        if flag:
            if intervals and intervals[-1][1]==position:
                intervals[-1][1]=end
            else:
                intervals.append([position,end])
        position=end
    labels=[-100]*len(ids)
    boundary=set()
    for lo,hi in intervals:
        left=bisect.bisect_left(starts,lo)
        right=bisect.bisect_right(ends,hi)
        if left<right:labels[left:right]=ids[left:right]
        overlap_left=bisect.bisect_right(ends,lo)
        overlap_right=bisect.bisect_left(starts,hi)
        if left>=right:
            boundary.update(range(overlap_left,overlap_right))
        else:
            boundary.update(range(overlap_left,min(left,overlap_right)))
            boundary.update(range(max(right,overlap_left),overlap_right))
    assert labels[0]==labels[-1]==-100 and any(y!=-100 for y in labels)
    thinking_tokens=0
    for lo,hi in thinking_intervals:
        left=bisect.bisect_left(starts,lo);right=bisect.bisect_right(ends,hi)
        assert all(labels[i]==ids[i] for i in range(left,right)), 'Thinking labels were masked'
        thinking_tokens+=max(0,right-left)
    if any(m.get('reasoning_content') and not m.get('reasoning_content_mask') for m in row['messages']):
        assert thinking_tokens>0, 'Original thinking is absent from supervision'
    return ids,labels,dict(boundary_tokens_conservatively_masked=len(boundary),masked_field_spans=masked_fields,thinking_supervised_tokens=thinking_tokens)
