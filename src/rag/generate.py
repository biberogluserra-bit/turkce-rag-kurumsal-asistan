"""Getirilen parçalardan kaynak gösteren Türkçe cevap üretimi (CPU'da küçük açık model)."""
from __future__ import annotations

import re

from . import config
from .ingest import Chunk

SYSTEM_PROMPT = (
    "Sen Örnek Teknoloji A.Ş. çalışanlarına şirket belgelerinden cevap veren bir asistansın. "
    "Yalnızca sana verilen kaynaklardaki bilgileri kullan, kendi bilgini ekleme. "
    "Cevabı Türkçe, kısa ve net yaz. Kullandığın her bilginin sonuna kaynak numarasını "
    "köşeli parantezle yaz, örneğin [1]. "
    f"Sorunun cevabı kaynaklarda yoksa yalnızca şunu yaz: \"{config.REFUSAL_TEXT}\""
)


def build_messages(question: str, chunks: list[Chunk]) -> list[dict]:
    sources = "\n\n".join(f"[{i}] {c.citation()}\n{c.text}" for i, c in enumerate(chunks, 1))
    user = f"Kaynaklar:\n{sources}\n\nSoru: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def cited_numbers(answer: str) -> list[int]:
    """Cevaptaki [1], [2, 3] gibi kaynak numaraları."""
    out = []
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        out += [int(x) for x in re.findall(r"\d+", group)]
    return out


class Generator:
    def __init__(self, model_name: str = config.GENERATION_MODEL, max_new_tokens: int = 160):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(0)
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # float32: CPU ve GPU'da aynı açgözlü (greedy) çıktıya en yakın sonuç için
        self.device = config.get_device()
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def answer(self, question: str, chunks: list[Chunk]) -> str:
        import torch

        if not chunks:
            return config.REFUSAL_TEXT
        kwargs = {}
        if "Qwen3" in self.model_name:
            kwargs["enable_thinking"] = False   # Qwen3'te düşünme modunu kapat
        prompt = self.tok.apply_chat_template(build_messages(question, chunks), tokenize=False,
                                              add_generation_prompt=True, **kwargs)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, repetition_penalty=1.05)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.strip()
