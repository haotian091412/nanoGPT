"""
文本差异分析模块 - LCS、差异统计等
"""
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import difflib


@dataclass
class TokenDiff:
    token: str
    is_common: bool
    position: int


@dataclass
class PairComparison:
    seed1: int
    seed2: int
    lcs_length: int
    lcs_tokens: List[str]
    similarity: float
    diff_ratio: float
    different_tokens_count: int
    token_diffs: List[Dict[str, Any]]


@dataclass
class MultiComparisonResult:
    seeds: List[int]
    prompt_tokens: List[str]
    all_tokens: Dict[int, List[str]]
    pairwise_comparisons: List[PairComparison]
    overall_stats: Dict[str, float]


class TextAnalyzer:
    
    @staticmethod
    def lcs(tokens1: List[str], tokens2: List[str]) -> Tuple[List[str], int]:
        m, n = len(tokens1), len(tokens2)
        
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if tokens1[i - 1] == tokens2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        
        i, j = m, n
        lcs_tokens = []
        while i > 0 and j > 0:
            if tokens1[i - 1] == tokens2[j - 1]:
                lcs_tokens.append(tokens1[i - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] > dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        
        lcs_tokens.reverse()
        return lcs_tokens, dp[m][n]
    
    @staticmethod
    def sequence_matcher_similarity(seq1: List[str], seq2: List[str]) -> float:
        sm = difflib.SequenceMatcher(None, seq1, seq2)
        return sm.ratio()
    
    @staticmethod
    def get_token_diffs(tokens1: List[str], tokens2: List[str]) -> Tuple[List[Dict], List[Dict]]:
        sm = difflib.SequenceMatcher(None, tokens1, tokens2)
        
        diffs1 = []
        diffs2 = []
        
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == 'equal':
                for idx in range(i1, i2):
                    diffs1.append({'token': tokens1[idx], 'is_common': True, 'position': idx})
                for idx in range(j1, j2):
                    diffs2.append({'token': tokens2[idx], 'is_common': True, 'position': idx})
            elif tag == 'replace':
                for idx in range(i1, i2):
                    diffs1.append({'token': tokens1[idx], 'is_common': False, 'position': idx})
                for idx in range(j1, j2):
                    diffs2.append({'token': tokens2[idx], 'is_common': False, 'position': idx})
            elif tag == 'delete':
                for idx in range(i1, i2):
                    diffs1.append({'token': tokens1[idx], 'is_common': False, 'position': idx})
            elif tag == 'insert':
                for idx in range(j1, j2):
                    diffs2.append({'token': tokens2[idx], 'is_common': False, 'position': idx})
        
        return diffs1, diffs2
    
    @classmethod
    def compare_pair(
        cls,
        tokens1: List[str],
        tokens2: List[str],
        seed1: int,
        seed2: int
    ) -> PairComparison:
        lcs_tokens, lcs_length = cls.lcs(tokens1, tokens2)
        
        max_len = max(len(tokens1), len(tokens2))
        min_len = min(len(tokens1), len(tokens2))
        
        similarity = cls.sequence_matcher_similarity(tokens1, tokens2)
        
        diff_ratio = 1.0 - similarity
        
        different_count = max(0, (len(tokens1) - lcs_length)) + max(0, (len(tokens2) - lcs_length))
        
        diffs1, diffs2 = cls.get_token_diffs(tokens1, tokens2)
        
        return PairComparison(
            seed1=seed1,
            seed2=seed2,
            lcs_length=lcs_length,
            lcs_tokens=lcs_tokens,
            similarity=similarity,
            diff_ratio=diff_ratio,
            different_tokens_count=different_count,
            token_diffs=[
                {'seed': seed1, 'diffs': diffs1},
                {'seed': seed2, 'diffs': diffs2}
            ]
        )
    
    @classmethod
    def compare_multiple(
        cls,
        all_tokens: Dict[int, List[str]],
        prompt_tokens: List[str]
    ) -> MultiComparisonResult:
        seeds = list(all_tokens.keys())
        
        pairwise_comparisons = []
        similarities = []
        diff_ratios = []
        lcs_lengths = []
        
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                seed1, seed2 = seeds[i], seeds[j]
                tokens1, tokens2 = all_tokens[seed1], all_tokens[seed2]
                
                comparison = cls.compare_pair(tokens1, tokens2, seed1, seed2)
                pairwise_comparisons.append(comparison)
                
                similarities.append(comparison.similarity)
                diff_ratios.append(comparison.diff_ratio)
                lcs_lengths.append(comparison.lcs_length)
        
        avg_similarity = sum(similarities) / len(similarities) if similarities else 0.0
        avg_diff_ratio = sum(diff_ratios) / len(diff_ratios) if diff_ratios else 0.0
        avg_lcs_length = sum(lcs_lengths) / len(lcs_lengths) if lcs_lengths else 0.0
        
        max_tokens = max(len(tokens) for tokens in all_tokens.values())
        min_tokens = min(len(tokens) for tokens in all_tokens.values())
        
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
            prompt_tokens=prompt_tokens,
            all_tokens=all_tokens,
            pairwise_comparisons=pairwise_comparisons,
            overall_stats=overall_stats,
        )
