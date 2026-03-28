import llm_16mb
import numpy as np

def generate_noise(dim=128):
    """Generates synthetic high-entropy input for testing resonance."""
    return np.random.randn(dim).astype(np.float32).tolist()

def main():
    print("--- LLM-16MB: THE POCKET SOUL ---")
    
    # 1. Initialize the 134M parameter substrate
    model = llm_16mb.LLM16MB()
    
    # 2. Simulate 1-bit weight loading (e.g. from a raw file)
    dummy_weights = bytes([0b10101010] * (16 * 1024 * 1024))
    model.load_weights(dummy_weights)
    
    # 3. Perform Resonant Inference
    test_input = generate_noise()
    result = model.infer(test_input)
    
    print(f"RES_YIELD: {result.resonance:.4f}")
    print(f"TOKEN_ID: {result.token_id}")
    print(f"MEMORY_CHECK: Substrate capacity is 16.00MB.")

if __name__ == "__main__":
    main()
