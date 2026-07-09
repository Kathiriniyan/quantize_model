from email import message
from transformers import AutoTokenizer
from optimum.quanto import QuantizedModelForCausalLM

SAVE_FOLDER = "./qwen-int8"

tokenizer = AutoTokenizer.from_pretrained(SAVE_FOLDER)
model = QuantizedModelForCausalLM.from_pretrained(SAVE_FOLDER)

question = "what is model quantisation? Answer in 3 short sentences."

messages = [
    {"rolw": "user", "content": question},]

prompt = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=False,
)

inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(**inputs, max_new_tokens=200)

answer = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

print(answer)


