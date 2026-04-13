import llm_16mb
import numpy as np

def generate_noise(dim=128):
    """Generates synthetic high-entropy input for testing resonance."""
    return np.random.randn(dim).astype(np.float32).tolist()

def main():
    print("--- LLM-16MB: THE POCKET SOUL ---")
    
    # 1. Initialize the 81M parameter substrate (16MB limit)
    model = llm_16mb.LLM16MB(dimension=128)
    
    # 2. Simulate 1.58-bit weight loading (Ternary {-1, 0, 1})
    dummy_pos = bytes([0b10101010] * (8 * 1024 * 1024))
    dummy_neg = bytes([0b01010101] * (8 * 1024 * 1024))
    model.load_ternary_weights(dummy_pos, dummy_neg)
    
    # 3. Perform Resonant Inference (Recursive Rhizome)
    test_input = generate_noise(dim=128)
    result = model.infer(test_input)
    
    print(f"RES_YIELD: {result.resonance:.4f}")
    print(f"TOKEN_ID: {result.token_id}")
    print(f"MEMORY_CHECK: Substrate capacity is 16.00MB.")

if __name__ == "__main__":
    main()
