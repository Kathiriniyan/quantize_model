from transformers import AutoModelForCausalLM , AutoTokenizer
from optimum.quanto import QuantizedModelForCausalLM, qint8

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
SAVE_FOLDER = "./qwen-int8"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

small_model = QuantizedModelForCausalLM.quantize(model, weights=qint8)

small_model.save_pretrained(SAVE_FOLDER)
tokenizer.save_pretrained(SAVE_FOLDER)