import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams


# Load model and tokenizer (traditional way)
model_name = "facebook/opt-1.3b"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    torch_dtype=torch.float16,
    device_map="auto"
)

# Add padding token
tokenizer.pad_token = tokenizer.eos_token

def generate_traditional(prompts, max_new_tokens=50):
    """Traditional generation - processes one by one"""
    results = []
    start_time = time.time()
    
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        results.append(response)
    
    end_time = time.time()
    return results, end_time - start_time

# Test prompts
system_prompts = """
You are an expert AI tutor. Explain concepts clearly and simply using analogies when helpful. Ask guiding questions to help students understand rather than giving direct answers. Provide relevant examples and encourage critical thinking. Be patient, supportive, and adapt your teaching style to each student's learning pace and specific needs.
"""
test_prompts = [
    "The future of AI is",
    "Climate change requires",
    "Space exploration helps",
    "Education technology can",
    "Renewable energy sources"
]
test_prompts = [system_prompts + prompt for prompt in test_prompts]

print("=== Traditional Method ===")
traditional_results, traditional_time = generate_traditional(test_prompts)

print(f"Time taken: {traditional_time:.2f} seconds")
print(f"Requests processed: {len(test_prompts)}")
print(f"Throughput: {len(test_prompts)/traditional_time:.2f} requests/second")
print()


def generate_traditional_batched(prompts, max_new_tokens=50):
    """Traditional batched generation"""
    start_time = time.time()
    
    # Tokenize all prompts
    inputs = tokenizer(
        prompts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True
        )
    
    results = []
    for output in outputs:
        response = tokenizer.decode(output, skip_special_tokens=True)
        results.append(response)
    
    end_time = time.time()
    return results, end_time - start_time

print("=== Traditional Batched Method ===")
traditional_batch_results, traditional_batch_time = generate_traditional_batched(test_prompts)

print(f"Time taken: {traditional_batch_time:.2f} seconds")
print(f"Requests processed: {len(test_prompts)}")
print(f"Throughput: {len(test_prompts)/traditional_batch_time:.2f} requests/second")
print()

del model

# Initialize vLLM engine
print("=== vLLM Method ===")
llm = LLM(
    model="microsoft/DialoGPT-medium",
    dtype="float16",
    max_model_len=2048,  # Adjust based on your GPU memory
    gpu_memory_utilization=0.8
)

# Set sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    max_tokens=50,
    top_p=0.9
)

def generate_vllm(prompts):
    """vLLM generation - optimized batching"""
    start_time = time.time()
    
    outputs = llm.generate(prompts, sampling_params)
    
    results = []
    for output in outputs:
        response = output.outputs[0].text
        results.append(output.prompt + response)
    
    end_time = time.time()
    return results, end_time - start_time

# Same test prompts
vllm_results, vllm_time = generate_vllm(test_prompts)

print(f"Time taken: {vllm_time:.2f} seconds")
print(f"Requests processed: {len(test_prompts)}")
print(f"Throughput: {len(test_prompts)/vllm_time:.2f} requests/second")
print()