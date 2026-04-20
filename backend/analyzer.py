"""
文本差异分析模块 - LCS、差异统计等
"""
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field
import difflib


@dataclass
class CommonTokenInfo:
    token_id: int
    is_prompt: bool
    in_seeds: List[int] = field(default_factory=list)


@dataclass
class PairComparison:
    seed1: int
    seed2: int
    lcs_length: int
    lcs_token_ids: List[int]
    similarity: float
    diff_ratio: float
    different_tokens_count: int


@dataclass
class MultiComparisonResult:
    seeds: List[int]
    prompt_token_count: int
    all_token_ids: Dict[int, List[int]]
    common_token_ids: set
    pairwise_comparisons: List[PairComparison]
    overall_stats: Dict[str, float]


class TextAnalyzer:
    
    @staticmethod
    def lcs(token_ids1: List[int], token_ids2: List[int]) -> Tuple[List[int], int]:
        m, n = len(token_ids1), len(token_ids2)
        
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if token_ids1[i - 1] == token_ids2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        
        i, j = m, n
        lcs_token_ids = []
        while i > 0 and j > 0:
            if token_ids1[i - 1] == token_ids2[j - 1]:
                lcs_token_ids.append(token_ids1[i - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] > dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        
        lcs_token_ids.reverse()
        return lcs_token_ids, dp[m][n]
    
    @staticmethod
    def sequence_matcher_similarity(seq1: List[int], seq2: List[int]) -> float:
        sm = difflib.SequenceMatcher(None, seq1, seq2)
        return sm.ratio()
    
    @classmethod
    def compare_pair(
        cls,
        token_ids1: List[int],
        token_ids2: List[int],
        seed1: int,
        seed2: int
    ) -> PairComparison:
        lcs_token_ids, lcs_length = cls.lcs(token_ids1, token_ids2)
        
        similarity = cls.sequence_matcher_similarity(token_ids1, token_ids2)
        
        diff_ratio = 1.0 - similarity
        
        different_count = max(0, (len(token_ids1) - lcs_length)) + max(0, (len(token_ids2) - lcs_length))
        
        return PairComparison(
            seed1=seed1,
            seed2=seed2,
            lcs_length=lcs_length,
            lcs_token_ids=lcs_token_ids,
            similarity=similarity,
            diff_ratio=diff_ratio,
            different_tokens_count=different_count,
        )
    
    @classmethod
    def find_common_tokens(
        cls,
        all_token_ids: Dict[int, List[int]],
        prompt_token_count: int
    ) -> set:
        if not all_token_ids:
            return set()
        
        token_lists = list(all_token_ids.values())
        
        if not token_lists:
            return set()
        
        generated_token_sets = []
        for token_ids in token_lists:
            generated = set(token_ids[prompt_token_count:]) if prompt_token_count < len(token_ids) else set()
            generated_token_sets.append(generated)
        
        if not generated_token_sets:
            return set()
        
        common = generated_token_sets[0].copy()
        for token_set in generated_token_sets[1:]:
            common.intersection_update(token_set)
        
        return common
    
    @classmethod
    def compare_multiple(
        cls,
        all_token_ids: Dict[int, List[int]],
        prompt_token_count: int
    ) -> MultiComparisonResult:
        seeds = list(all_token_ids.keys())
        
        pairwise_comparisons = []
        similarities = []
        diff_ratios = []
        lcs_lengths = []
        
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                seed1, seed2 = seeds[i], seeds[j]
                token_ids1, token_ids2 = all_token_ids[seed1], all_token_ids[seed2]
                
                comparison = cls.compare_pair(token_ids1, token_ids2, seed1, seed2)
                pairwise_comparisons.append(comparison)
                
                similarities.append(comparison.similarity)
                diff_ratios.append(comparison.diff_ratio)
                lcs_lengths.append(comparison.lcs_length)
        
        avg_similarity = sum(similarities) / len(similarities) if similarities else 0.0
        avg_diff_ratio = sum(diff_ratios) / len(diff_ratios) if diff_ratios else 0.0
        avg_lcs_length = sum(lcs_lengths) / len(lcs_lengths) if lcs_lengths else 0.0
        
        max_tokens = max(len(tokens) for tokens in all_token_ids.values())
        min_tokens = min(len(tokens) for tokens in all_token_ids.values())
        
        common_token_ids = cls.find_common_tokens(all_token_ids, prompt_token_count)
        
        overall_stats = {
            'average_similarity': round(avg_similarity, 4),
            'average_diff_ratio': round(avg_diff_ratio, 4),
            'average_lcs_length': round(avg_lcs_length, 2),
            'max_tokens_generated': max_tokens,
            'min_tokens_generated': min_tokens,
            'number_of_seeds': len(seeds),
        }
        
        return MultiComparisonResult(
            seeds=seeds,
            prompt_token_count=prompt_token_count,
            all_token_ids=all_token_ids,
            common_token_ids=common_token_ids,
            pairwise_comparisons=pairwise_comparisons,
            overall_stats=overall_stats,
        )
