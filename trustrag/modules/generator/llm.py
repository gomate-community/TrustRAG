#!/usr/bin/env python
# -*- coding:utf-8 _*-
"""
Local (Hugging Face transformers) chat models.

``TransformersChat`` exposes the same ``chat(system, history, gen_conf)``
interface as the API clients in :mod:`trustrag.modules.generator.chat`, so a
local model can be dropped into :class:`trustrag.applications.RagApplication`.

The older ``GLM4Chat`` / ``Qwen3Chat`` / ... classes keep their original
``chat(prompt, history, content)`` signature for existing scripts.

torch and transformers are imported lazily so that this module can be
imported without them.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from trustrag.modules.prompt.templates import CHAT_PROMPT_TEMPLATES, SYSTEM_PROMPT


def _default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _strip_think(text: str) -> str:
    """Drop a leading ``<think>...</think>`` block produced by reasoning models."""
    end = text.rfind("</think>")
    return text[end + len("</think>"):].strip() if end != -1 else text.strip()


class TransformersChat:
    """Generic chat wrapper around a local ``AutoModelForCausalLM`` with a chat template."""

    def __init__(self, model_name_or_path: str, device: Optional[str] = None,
                 torch_dtype: str = "auto", max_new_tokens: int = 2048,
                 trust_remote_code: bool = True):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name_or_path
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        load_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype, "trust_remote_code": trust_remote_code}
        if device:
            self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs).to(device)
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name_or_path, device_map="auto", **load_kwargs)
            except (ImportError, ValueError):  # accelerate missing
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name_or_path, **load_kwargs).to(_default_device())
        self.model.eval()
        logger.info(f"Loaded local chat model from {model_name_or_path}")

    @classmethod
    def from_settings(cls, settings) -> "TransformersChat":
        kwargs: Dict[str, Any] = {"device": settings.device}
        if settings.max_tokens:
            kwargs["max_new_tokens"] = settings.max_tokens
        return cls(settings.model, **kwargs)

    def chat(self, system: Optional[str], history: List[Dict[str, str]],
             gen_conf: Optional[dict] = None) -> Tuple[str, int]:
        import torch

        gen_conf = dict(gen_conf or {})
        messages = [m for m in history if not (system and m.get("role") == "system")]
        if system:
            messages = [{"role": "system", "content": system}] + messages
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        max_new_tokens = gen_conf.pop("max_tokens", None) or self.max_new_tokens
        temperature = gen_conf.pop("temperature", None)
        kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature:
            kwargs.update(do_sample=True, temperature=temperature)
        else:
            kwargs.update(do_sample=False)
        with torch.no_grad():
            output = self.model.generate(**inputs, **kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _strip_think(answer), int(output.shape[1])

    def chat_streamly(self, system, history, gen_conf=None):
        answer, tokens = self.chat(system, history, gen_conf)
        yield answer
        yield tokens


# --------------------------------------------------------------------------
# Legacy model-specific wrappers: chat(prompt, history, content) -> (answer, history)
# --------------------------------------------------------------------------
class BaseModel:
    def __init__(self, path: str = '') -> None:
        self.path = path

    def chat(self, prompt: str, history: List[dict], content: str) -> Any:
        raise NotImplementedError

    def load_model(self):
        pass


class OpenAIChat(BaseModel):
    """Deprecated: use :class:`trustrag.modules.generator.chat.OpenAIChat`."""

    def __init__(self, path: str = '', model: str = "gpt-3.5-turbo-1106") -> None:
        super().__init__(path)
        self.model = model

    def chat(self, prompt: str, history: List[dict], content: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL") or None)
        messages = list(history) + [{
            'role': 'user',
            'content': CHAT_PROMPT_TEMPLATES['RAG_PROMPT_TEMPALTE'].format(question=prompt, context=content),
        }]
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=150,
            temperature=0.1
        )
        return response.choices[0].message.content


class InternLMChat(BaseModel):
    def __init__(self, path: str = '') -> None:
        super().__init__(path)
        self.load_model()

    def chat(self, prompt: str, history: Optional[List] = None, content: str = '') -> str:
        prompt = CHAT_PROMPT_TEMPLATES['InternLM_PROMPT_TEMPALTE'].format(question=prompt, context=content)
        response, _ = self.model.chat(self.tokenizer, prompt, list(history or []))
        return response

    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, torch_dtype=torch.float16, trust_remote_code=True).to(_default_device())


class GLM3Chat(BaseModel):
    def __init__(self, path: str = '') -> None:
        super().__init__(path)
        self.load_model()

    def chat(self, prompt: str, history=None, content: str = '', llm_only: bool = False) -> tuple[Any, Any]:
        if not llm_only:
            prompt = CHAT_PROMPT_TEMPLATES['GLM_PROMPT_TEMPALTE'].format(
                system_prompt=SYSTEM_PROMPT, question=prompt, context=content)
        response, history = self.model.chat(self.tokenizer, prompt, list(history or []), max_length=32000,
                                            num_beams=1, do_sample=True, top_p=0.8, temperature=0.2)
        return response, history

    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, torch_dtype=torch.float16, trust_remote_code=True).to(_default_device())


class GLM4Chat(BaseModel):
    def __init__(self, path: str = '') -> None:
        super().__init__(path)
        self.load_model()

    def chat(self, prompt: str, history=None, content: str = '', llm_only: bool = False) -> tuple[Any, Any]:
        import torch

        if not llm_only:
            prompt = CHAT_PROMPT_TEMPLATES['GLM_PROMPT_TEMPALTE'].format(
                system_prompt=SYSTEM_PROMPT, question=prompt, context=content)
        prompt = prompt.encode("utf-8", 'ignore').decode('utf-8', 'ignore')
        inputs = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                    add_generation_prompt=True,
                                                    tokenize=True,
                                                    return_tensors="pt",
                                                    return_dict=True)
        inputs = inputs.to(self.model.device)
        gen_kwargs = {"max_length": 5120, "do_sample": False, "top_k": 1}
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
            outputs = outputs[:, inputs['input_ids'].shape[1]:]
            output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return output, []

    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        ).to(_default_device()).eval()


class QwenChat(BaseModel):
    def __init__(self, path: str = '', system_prompt: str = "你是一个乐于助人的AI助手。") -> None:
        super().__init__(path)
        self.system_prompt = system_prompt
        self.load_model()

    def chat(self, prompt: str, history: Optional[List] = None, content: str = '',
             llm_only: bool = False) -> tuple[Any, Any]:
        if not llm_only:
            prompt = CHAT_PROMPT_TEMPLATES['DF_QWEN_PROMPT_TEMPLATE2'].format(question=prompt, context=content)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(model_inputs.input_ids, max_new_tokens=1024, do_sample=False)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response, list(history or [])

    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)


class Qwen3Chat(BaseModel):
    def __init__(self, path: str = '', max_new_tokens: int = 32768) -> None:
        super().__init__(path)
        self.max_new_tokens = max_new_tokens
        self.load_model()

    def chat(self, prompt: str, history: Optional[List] = None, content: str = '', llm_only: bool = False,
             enable_thinking: bool = True) -> tuple[Any, Any]:
        if not llm_only:
            prompt = CHAT_PROMPT_TEMPLATES.get('DF_QWEN_PROMPT_TEMPLATE2', '{question}\n\n上下文：{context}').format(
                question=prompt, context=content)
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=self.max_new_tokens)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        response = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return _strip_think(response), list(history or [])

    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, torch_dtype="auto", device_map="auto", trust_remote_code=True)
        logger.info("Qwen3 model loaded successfully")
