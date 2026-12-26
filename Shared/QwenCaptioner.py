import importlib.util
import logging

logger = logging.getLogger(__name__)


class QwenCaptioner:
    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct"):
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._device = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "QwenCaptioner needs 'torch' and 'transformers'. Install them with: "
                "pip install -r requirements.txt"
            ) from exc

        logger.info("Loading Qwen2-VL model: %s...", self.model_name)
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name,
            dtype=torch.float16,
            device_map="auto",
        )
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._device = next(self._model.parameters()).device
        logger.info("Qwen2-VL loaded on %s.", self._device)

    @staticmethod
    def is_available() -> bool:
        """True when torch/transformers are installed and a CUDA GPU is present.

        No model is loaded. Without a GPU the 2B model is too slow and needs
        too much RAM, so captioning is skipped and images stay uncaptioned.
        """
        if (
            importlib.util.find_spec("torch") is None
            or importlib.util.find_spec("transformers") is None
        ):
            return False
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    @property
    def model(self):
        """Return the model, load it first if needed."""
        if self._model is None:
            self.load()
        return self._model

    @property
    def processor(self):
        if self._processor is None:
            self.load()
        return self._processor

    @property
    def device(self):
        if self._device is None:
            self.load()
        return self._device

    def caption(
        self,
        image,
        prompt_text: str,
        max_new_tokens: int = 256,
        num_beams: int = 1,
        repetition_penalty: float = 1.12,
        no_repeat_ngram_size: int = 4,
    ) -> str:
        """Generate a caption for one image.

        Greedy decoding is the default (num_beams=1). Pass num_beams > 1 only
        when a beam search is really wanted; it is slower.
        """
        import torch

        model, processor, device = self.model, self.processor, self.device
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text],
            images=[image.convert("RGB")],
            padding=True,
            return_tensors="pt",
        ).to(device)

        generate_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
        }
        if num_beams and int(num_beams) > 1:
            generate_kwargs["num_beams"] = int(num_beams)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, **generate_kwargs)

        generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
