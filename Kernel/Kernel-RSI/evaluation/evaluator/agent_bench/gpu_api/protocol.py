"""Versioned, JSON-only verification contract."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {'completed', 'failed', 'cancelled'}
IDENTIFIER = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$')

class JobRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request_id: str = Field(pattern=IDENTIFIER.pattern)
    batch_id: str = Field(pattern=IDENTIFIER.pattern)
    operator: str
    dataset: str
    source: str = Field(min_length=1, max_length=2_000_000)
    purpose: Literal['iteration', 'final']
    timeout: int = Field(gt=0, le=1800)
    retry_of: str | None = None
    suite_id: str | None = None
    unit_id: str | None = None
    suite_digest: str | None = None
    control: Literal["positive", "negative", "dataset"] | None = None

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()


def manifest(root: Path = ROOT):
    operators = sorted(p.stem.replace('__', '::', 1) for p in (root/'agent_bench/prompts/KernelGenBench').glob('*.md'))
    if len(operators) != 210 or len(set(operators)) != 210:
        raise ValueError('expected exactly 210 unique baseline operators')
    def digest(paths):
        h = hashlib.sha256()
        for p in sorted(paths):
            h.update(str(p.relative_to(root)).encode()); h.update(p.read_bytes())
        return h.hexdigest()
    native=[p for p in (root/'native_references').rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.o')
            and not p.name.startswith('.ninja') and p.name!='build.ninja']
    revision_path=root/'EVALUATION_REVISION.json'
    revision=json.loads(revision_path.read_text()) if revision_path.exists() else {}
    suite_catalog=root/'gpu_suites/catalog.json'
    return {'operators': operators,
            'evaluation_revision': revision.get('revision','official_original'),
            'official_testset_unmodified': revision.get('official_testset_unmodified',True),
            'native_reference_version': digest(native) if native else None,
            'suite_catalog_version': hashlib.sha256(suite_catalog.read_bytes()).hexdigest() if suite_catalog.exists() else None,
            'baseline_revision': json.loads((root/'BASELINE.json').read_text())['revision'],
            'tests_version': digest(list((root/'src/kernelgenbench/accuracy').rglob('*.py')) + ([root/'src/sandbox/utils/indexer_quant_case.py'] if (root/'src/sandbox/utils/indexer_quant_case.py').exists() else [])),
            'code_version': digest(list((root/'src').rglob('*.py')) + list((root/'agent_bench').rglob('*.py')) + list((root/'agent_bench/methods').rglob('*.md')) + list((root/'infra/siflow').rglob('*.py')) + list(root.glob('requirements*.txt')) + native + ([revision_path] if revision_path.exists() else [])),
            'prompts_version': digest((root/'agent_bench/prompts/KernelGenBench').glob('*.md'))}


def validate_operator(req: JobRequest, operators):
    if req.suite_id or req.unit_id or req.control:
        from .suites import resolve
        if not req.suite_id or not req.unit_id or req.dataset != 'KernelGenBench-Supplement':
            raise ValueError('suite requests require suite_id, unit_id and supplemental dataset')
        entry=resolve(req.suite_id, req.unit_id, req.operator)
        if req.suite_digest and req.suite_digest!=entry.get('digest'):raise ValueError('suite digest mismatch')
        req.suite_digest=entry.get('digest')
        return
    allowed = {'KernelGenBench': {'aten','vllm13','cublas'},
               'KernelGenBench-aten': {'aten'}, 'KernelGenBench-vllm': {'vllm13'},
               'KernelGenBench-cublas': {'cublas'}, 'KernelGenBench-nocublas': {'aten','vllm13'}}
    if req.operator not in operators or req.operator.split('::')[0] not in allowed.get(req.dataset, set()):
        raise ValueError('operator/dataset not in fixed server manifest')


def failure(kind, message):
    return dict(passed=False, total_tests=0, passed_tests=0, failed_tests=0,
                speedup=None, error=message, error_kind=kind)
