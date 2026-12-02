import torch
from langchain_core.runnables import RunnableLambda
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.config import LLM_MODEL_NAME


class LocalFlanT5LLM:
    """
    Lightweight Hugging Face Seq2Seq LLM wrapper exposed as a LangChain Runnable
    for grounded question answering and query reformulation.
    """

    def __init__(
        self,
        model_name: str = LLM_MODEL_NAME,
        max_new_tokens: int = 128,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, local_files_only=local_files_only
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompt_value) -> str:
        prompt_text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            min_new_tokens=4,
            do_sample=False,
            num_beams=3,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,
        )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def as_runnable(self) -> RunnableLambda:
        return RunnableLambda(self.generate)
