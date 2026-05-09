"""Model and tokenizer loading for LLaMA, GPT-2/GPT-Neo, and LoRA adapters."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(model_name: str, cache_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    return tokenizer


def load_base_model(model_name: str, cache_dir: str, method: str = "lora", device: str = None):
    """Load a base causal LM.  method='qlora' applies 4-bit quantisation."""
    if device is None:
        device = get_device()

    kwargs = dict(
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    if method == "qlora":
        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise ImportError("Install bitsandbytes for QLoRA: pip install bitsandbytes")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
    elif device == "cuda":
        kwargs["torch_dtype"] = torch.float16
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if device not in ("cuda",) and method != "qlora":
        model = model.to(device)

    return model, device


def load_model_with_adapter(
    model_name: str,
    adapter_path: str,
    cache_dir: str,
    device: str = None,
):
    """Load base model and attach a saved LoRA adapter."""
    model, device = load_base_model(model_name, cache_dir, method="lora", device=device)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, device
