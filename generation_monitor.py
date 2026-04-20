"""
Real-time generation monitoring and detection for language models.
"""

import json
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import numpy as np


class GenerationMonitor:
    """
    Monitor model generation in real-time, detecting:
    1. Repetition (n-gram based)
    2. Quality degradation (entropy based)
    """
    
    def __init__(
        self,
        ngram_size: int = 4,
        repetition_threshold: int = 3,
        entropy_window_size: int = 10,
        entropy_drop_threshold: float = 0.5,
        min_entropy_threshold: float = 1.0,
    ):
        """
        Initialize the generation monitor.
        
        Args:
            ngram_size: Size of n-grams to check for repetition
            repetition_threshold: Number of consecutive n-gram repetitions to trigger detection
            entropy_window_size: Window size for entropy calculation
            entropy_drop_threshold: Relative drop in entropy to trigger anomaly
            min_entropy_threshold: Absolute entropy below which is considered anomalous
        """
        self.ngram_size = ngram_size
        self.repetition_threshold = repetition_threshold
        self.entropy_window_size = entropy_window_size
        self.entropy_drop_threshold = entropy_drop_threshold
        self.min_entropy_threshold = min_entropy_threshold
        
        # State tracking
        self.step = 0
        self.generated_tokens: List[int] = []
        self.generated_text: str = ""
        self.history: List[Dict] = []
        
        # N-gram tracking
        self.ngram_positions: Dict[Tuple, List[int]] = defaultdict(list)
        self.consecutive_repetition_count = 0
        
        # Entropy tracking
        self.entropy_history: List[float] = []
        
    def calculate_entropy(self, probs: np.ndarray) -> float:
        """
        Calculate entropy from probability distribution.
        
        Args:
            probs: Probability distribution over vocabulary (1D array)
            
        Returns:
            Entropy value
        """
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        return float(entropy)
    
    def check_ngram_repetition(self, new_token: int) -> Tuple[bool, Optional[Tuple], Optional[int]]:
        """
        Check if adding a new token creates a repeated n-gram.
        
        Args:
            new_token: The new token being added
            
        Returns:
            Tuple of (is_repetition, repeated_ngram, repetition_start_pos)
        """
        self.generated_tokens.append(new_token)
        
        if len(self.generated_tokens) < self.ngram_size:
            return False, None, None
        
        current_ngram = tuple(self.generated_tokens[-self.ngram_size:])
        current_pos = len(self.generated_tokens) - self.ngram_size
        
        if current_ngram in self.ngram_positions:
            is_repetition = True
            repetition_start = self.ngram_positions[current_ngram][-1]
        else:
            is_repetition = False
            repetition_start = None
        
        self.ngram_positions[current_ngram].append(current_pos)
        
        return is_repetition, current_ngram if is_repetition else None, repetition_start
    
    def check_consecutive_repetition(self, is_repetition: bool) -> bool:
        """
        Check for consecutive n-gram repetitions.
        
        Args:
            is_repetition: Whether current step is a repetition
            
        Returns:
            True if consecutive repetition threshold exceeded
        """
        if is_repetition:
            self.consecutive_repetition_count += 1
        else:
            self.consecutive_repetition_count = 0
        
        return self.consecutive_repetition_count >= self.repetition_threshold
    
    def check_entropy_anomaly(self, entropy: float) -> Tuple[bool, str]:
        """
        Check if entropy indicates quality degradation.
        
        Args:
            entropy: Current step entropy
            
        Returns:
            Tuple of (is_anomaly, reason)
        """
        self.entropy_history.append(entropy)
        
        if len(self.entropy_history) < self.entropy_window_size:
            return False, ""
        
        if entropy < self.min_entropy_threshold:
            return True, f"Entropy {entropy:.3f} below minimum threshold {self.min_entropy_threshold}"
        
        window = self.entropy_history[-self.entropy_window_size:]
        mean_entropy = np.mean(window[:-1])
        
        if mean_entropy > 0:
            relative_drop = (mean_entropy - entropy) / mean_entropy
            if relative_drop > self.entropy_drop_threshold:
                return True, f"Entropy dropped by {relative_drop*100:.1f}% from average {mean_entropy:.3f} to {entropy:.3f}"
        
        return False, ""
    
    def step_monitor(
        self,
        new_token: int,
        probs: np.ndarray,
        current_text: str,
    ) -> Dict:
        """
        Monitor a single generation step.
        
        Args:
            new_token: The token generated in this step
            probs: Probability distribution for this step
            current_text: Full generated text so far
            
        Returns:
            Dictionary with step information
        """
        self.step += 1
        self.generated_text = current_text
        
        entropy = self.calculate_entropy(probs)
        
        is_ngram_repeat, repeated_ngram, repeat_start_pos = self.check_ngram_repetition(new_token)
        is_consecutive_repeat = self.check_consecutive_repetition(is_ngram_repeat)
        is_entropy_anomaly, anomaly_reason = self.check_entropy_anomaly(entropy)
        
        is_anomaly = is_consecutive_repeat or is_entropy_anomaly
        
        step_info = {
            "step": self.step,
            "token": new_token,
            "current_text": current_text,
            "entropy": entropy,
            "is_ngram_repeat": is_ngram_repeat,
            "repeated_ngram": list(repeated_ngram) if repeated_ngram else None,
            "repeat_start_pos": repeat_start_pos,
            "is_consecutive_repeat": is_consecutive_repeat,
            "consecutive_repeat_count": self.consecutive_repetition_count,
            "is_entropy_anomaly": is_entropy_anomaly,
            "anomaly_reason": anomaly_reason,
            "is_anomaly": is_anomaly,
        }
        
        self.history.append(step_info)
        return step_info
    
    def get_summary(self) -> Dict:
        """
        Get a summary of the generation monitoring.
        
        Returns:
            Summary dictionary
        """
        if not self.history:
            return {"error": "No generation history"}
        
        anomalies = [h for h in self.history if h["is_anomaly"]]
        repeats = [h for h in self.history if h["is_consecutive_repeat"]]
        entropy_anomalies = [h for h in self.history if h["is_entropy_anomaly"]]
        
        return {
            "total_steps": self.step,
            "total_anomalies": len(anomalies),
            "total_repetitions": len(repeats),
            "total_entropy_anomalies": len(entropy_anomalies),
            "first_anomaly_step": anomalies[0]["step"] if anomalies else None,
            "first_repetition_step": repeats[0]["step"] if repeats else None,
            "first_entropy_anomaly_step": entropy_anomalies[0]["step"] if entropy_anomalies else None,
            "avg_entropy": np.mean([h["entropy"] for h in self.history]),
            "min_entropy": min([h["entropy"] for h in self.history]),
            "max_entropy": max([h["entropy"] for h in self.history]),
        }
    
    def export_history(self, filepath: str):
        """
        Export monitoring history to JSON file.
        
        Args:
            filepath: Path to output JSON file
        """
        export_data = {
            "config": {
                "ngram_size": self.ngram_size,
                "repetition_threshold": self.repetition_threshold,
                "entropy_window_size": self.entropy_window_size,
                "entropy_drop_threshold": self.entropy_drop_threshold,
                "min_entropy_threshold": self.min_entropy_threshold,
            },
            "summary": self.get_summary(),
            "history": self.history,
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
