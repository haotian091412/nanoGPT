"""
Test script for the generation monitor module.
"""

import numpy as np
import json
from generation_monitor import GenerationMonitor


def test_entropy_calculation():
    """Test entropy calculation."""
    print("Testing entropy calculation...")
    
    monitor = GenerationMonitor()
    
    uniform_probs = np.ones(10) / 10
    entropy = monitor.calculate_entropy(uniform_probs)
    expected = np.log2(10)
    print(f"  Uniform distribution (10 classes): entropy={entropy:.4f}, expected≈{expected:.4f}")
    assert abs(entropy - expected) < 0.001, "Entropy calculation incorrect"
    
    peaked_probs = np.zeros(10)
    peaked_probs[0] = 0.99
    peaked_probs[1] = 0.01
    entropy = monitor.calculate_entropy(peaked_probs)
    print(f"  Peaked distribution: entropy={entropy:.4f}")
    assert entropy < 1.0, "Peaked distribution should have low entropy"
    
    print("  ✓ Entropy calculation tests passed")


def test_ngram_repetition():
    """Test n-gram repetition detection."""
    print("\nTesting n-gram repetition detection...")
    
    monitor = GenerationMonitor(ngram_size=3, repetition_threshold=2)
    
    sequence = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    
    for i, token in enumerate(sequence):
        is_repeat, ngram, start_pos = monitor.check_ngram_repetition(token)
        is_consecutive = monitor.check_consecutive_repetition(is_repeat)
        
        print(f"  Step {i+1}: token={token}, is_repeat={is_repeat}, consecutive_count={monitor.consecutive_repetition_count}")
        
        if i == 5:
            assert is_repeat, "Should detect repeat at step 6"
        if i == 6:
            assert is_consecutive, "Should detect consecutive repeat at step 7"
    
    print("  ✓ N-gram repetition tests passed")


def test_entropy_anomaly():
    """Test entropy anomaly detection."""
    print("\nTesting entropy anomaly detection...")
    
    monitor = GenerationMonitor(
        entropy_window_size=5,
        entropy_drop_threshold=0.5,
        min_entropy_threshold=2.0
    )
    
    normal_entropies = [5.0, 4.8, 5.2, 4.9, 5.1]
    drop_entropy = 2.0
    low_entropy = 1.0
    
    for i, ent in enumerate(normal_entropies):
        monitor.entropy_history.append(ent)
    
    is_anomaly, reason = monitor.check_entropy_anomaly(drop_entropy)
    print(f"  Entropy drop from ~5.0 to {drop_entropy}: is_anomaly={is_anomaly}")
    print(f"    Reason: {reason}")
    assert is_anomaly, "Should detect entropy drop anomaly"
    
    monitor2 = GenerationMonitor(
        entropy_window_size=3,
        min_entropy_threshold=2.0
    )
    monitor2.entropy_history = [3.0, 3.0]
    is_anomaly, reason = monitor2.check_entropy_anomaly(low_entropy)
    print(f"  Entropy below threshold ({low_entropy} < 2.0): is_anomaly={is_anomaly}")
    print(f"    Reason: {reason}")
    assert is_anomaly, "Should detect low entropy anomaly"
    
    print("  ✓ Entropy anomaly tests passed")


def test_full_monitoring():
    """Test full monitoring workflow."""
    print("\nTesting full monitoring workflow...")
    
    monitor = GenerationMonitor(
        ngram_size=3,
        repetition_threshold=2,
        entropy_window_size=5,
        entropy_drop_threshold=0.5,
        min_entropy_threshold=1.0
    )
    
    tokens = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 6]
    probs_list = [
        np.array([0.3, 0.4, 0.2, 0.1]),
        np.array([0.25, 0.35, 0.25, 0.15]),
        np.array([0.3, 0.3, 0.2, 0.2]),
        np.array([0.35, 0.3, 0.2, 0.15]),
        np.array([0.28, 0.32, 0.22, 0.18]),
        np.array([0.9, 0.05, 0.03, 0.02]),
        np.array([0.92, 0.04, 0.03, 0.01]),
        np.array([0.88, 0.06, 0.04, 0.02]),
        np.array([0.4, 0.3, 0.2, 0.1]),
        np.array([0.35, 0.35, 0.2, 0.1]),
        np.array([0.3, 0.3, 0.25, 0.15]),
        np.array([0.32, 0.28, 0.22, 0.18]),
    ]
    
    text = "Test text that repeats Test text that repeats"
    
    for i, (token, probs) in enumerate(zip(tokens, probs_list)):
        step_info = monitor.step_monitor(
            new_token=token,
            probs=probs,
            current_text=text[:i+10]
        )
        
        print(f"  Step {step_info['step']}: token={token}, entropy={step_info['entropy']:.3f}, "
              f"is_repeat={step_info['is_consecutive_repeat']}, is_anomaly={step_info['is_anomaly']}")
    
    summary = monitor.get_summary()
    print(f"\n  Summary: {json.dumps(summary, indent=2)}")
    
    assert len(monitor.history) == len(tokens), "History length mismatch"
    assert summary["total_steps"] == len(tokens), "Total steps mismatch"
    
    print("  ✓ Full monitoring tests passed")


def test_generate_sample_data():
    """Generate sample data for testing the frontend viewer."""
    print("\nGenerating sample data for frontend testing...")
    
    sample_data = {
        "samples": [
            {
                "sample_index": 0,
                "generated_text": "This is a test text. This is a test text. This is a test text. It keeps repeating the same phrase over and over again. The model seems to be stuck in a loop. The entropy drops significantly during repetition.",
                "monitoring_history": [],
                "summary": {
                    "total_steps": 50,
                    "total_anomalies": 15,
                    "total_repetitions": 12,
                    "total_entropy_anomalies": 5,
                    "first_anomaly_step": 15,
                    "first_repetition_step": 15,
                    "first_entropy_anomaly_step": 20,
                    "avg_entropy": 3.5,
                    "min_entropy": 0.8,
                    "max_entropy": 5.2
                },
                "config": {
                    "ngram_size": 4,
                    "repetition_threshold": 3,
                    "entropy_window_size": 10,
                    "entropy_drop_threshold": 0.5,
                    "min_entropy_threshold": 1.0
                }
            }
        ],
        "global_config": {
            "temperature": 0.8,
            "top_k": 200,
            "max_new_tokens": 500
        }
    }
    
    for step in range(1, 51):
        is_repeat = 15 <= step <= 30
        is_anomaly = (20 <= step <= 25) or (step == 40)
        
        if is_repeat:
            entropy = 1.5 if step < 20 else 0.8
        elif is_anomaly:
            entropy = 1.2
        else:
            entropy = 4.0 + np.random.randn() * 0.5
        
        step_info = {
            "step": step,
            "token": step % 100,
            "current_text": sample_data["samples"][0]["generated_text"][:step*5],
            "entropy": entropy,
            "is_ngram_repeat": is_repeat,
            "repeated_ngram": [1, 2, 3, 4] if is_repeat else None,
            "repeat_start_pos": 10 if is_repeat else None,
            "is_consecutive_repeat": is_repeat and step >= 17,
            "consecutive_repeat_count": step - 16 if is_repeat and step >= 17 else 0,
            "is_entropy_anomaly": is_anomaly,
            "anomaly_reason": f"Entropy {entropy:.3f} below minimum threshold 1.0" if entropy < 1.0 else "",
            "is_anomaly": is_repeat or is_anomaly
        }
        sample_data["samples"][0]["monitoring_history"].append(step_info)
    
    with open("sample_monitoring_data.json", "w", encoding="utf-8") as f:
        json.dump(sample_data, f, indent=2, ensure_ascii=False)
    
    print("  Sample data saved to: sample_monitoring_data.json")
    print("  You can use this file to test the monitor_viewer.html")
    print("  ✓ Sample data generation complete")


if __name__ == "__main__":
    print("=" * 60)
    print("Generation Monitor Test Suite")
    print("=" * 60)
    
    test_entropy_calculation()
    test_ngram_repetition()
    test_entropy_anomaly()
    test_full_monitoring()
    test_generate_sample_data()
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
