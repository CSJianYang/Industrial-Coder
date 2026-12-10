"""Use serialized Qwen3.6 tokenizers for both dense and MoE loaders."""
from pathlib import Path
import hashlib
import json

def install(model_dir):
    from swift.model.models.qwen import Qwen3_5MoeLoader,Qwen3_5Loader
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    root=Path(model_dir).resolve();architecture=json.loads((root/'config.json').read_text())['architectures'][0]
    loader=Qwen3_5MoeLoader if architecture=='Qwen3_5MoeForConditionalGeneration' else Qwen3_5Loader
    assert architecture in ['Qwen3_5MoeForConditionalGeneration','Qwen3_5ForConditionalGeneration']
    if getattr(loader,'_kgb_pinned_tokenizer_root',None)==str(root):return
    original=loader.get_processor
    def get_processor(self,path,config):
        processor=original(self,path,config)
        if Path(path).resolve()!=root:return processor
        previous=processor.tokenizer
        tokenizer=PreTrainedTokenizerFast.from_pretrained(str(root),local_files_only=True)
        reference=Tokenizer.from_file(str(root/'tokenizer.json'))
        for field in ['eos_token_id','pad_token_id','bos_token_id']:assert getattr(previous,field)==getattr(tokenizer,field),field
        for text in [' blocks T\u0303[c,q] = T','<|im_start|>assistant\n<think>\n测试\n</think>\n\n{}<|im_end|>\n']:
            assert tokenizer.encode(text,add_special_tokens=False)==reference.encode(text,add_special_tokens=False).ids
        assert json.loads(tokenizer.backend_tokenizer.to_str())['pre_tokenizer']==json.loads(reference.to_str())['pre_tokenizer']
        processor.tokenizer=tokenizer
        return processor
    loader.get_processor=get_processor;loader._kgb_pinned_tokenizer_root=str(root)
    return dict(tokenizer_sha256=hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest(),loader=loader.__name__,tokenizer='PreTrainedTokenizerFast')
