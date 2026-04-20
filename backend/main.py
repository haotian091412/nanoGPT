"""
FastAPI 后端 - 随机种子对比 API
"""
import sys
import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generator import GPT2Generator, GenerationResult, TokenSpan
from analyzer import TextAnalyzer, MultiComparisonResult


app = FastAPI(
    title="GPT-2 随机种子对比 API",
    description="对比不同随机种子下 GPT-2 生成结果的差异",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


generator: Optional[GPT2Generator] = None


def get_generator() -> GPT2Generator:
    global generator
    if generator is None:
        generator = GPT2Generator(model_type='gpt2')
    return generator


class GenerateRequest(BaseModel):
    prompt: str = "To be, or not to be, that is the question:"
    seeds: List[int] = [42, 1337, 2024, 8888, 9999]
    max_new_tokens: int = 150
    temperature: float = 0.8
    top_k: int = 200


class TokenSpanModel(BaseModel):
    token_id: int
    start: int
    end: int
    is_common: bool = False


class SeedResult(BaseModel):
    seed: int
    prompt: str
    generated_text: str
    token_ids: List[int]
    token_spans: List[TokenSpanModel]
    prompt_token_count: int
    generated_token_count: int
    prompt_char_count: int


class PairwiseComparison(BaseModel):
    seed1: int
    seed2: int
    lcs_length: int
    lcs_token_ids: List[int]
    similarity: float
    diff_ratio: float
    different_tokens_count: int


class OverallStats(BaseModel):
    average_similarity: float
    average_diff_ratio: float
    average_lcs_length: float
    max_tokens_generated: int
    min_tokens_generated: int
    number_of_seeds: int


class GenerateResponse(BaseModel):
    prompt: str
    prompt_token_count: int
    prompt_char_count: int
    results: List[SeedResult]
    pairwise_comparisons: List[PairwiseComparison]
    overall_stats: OverallStats
    common_token_ids: List[int]


@app.get("/")
async def root():
    return {"message": "GPT-2 随机种子对比 API 已启动", "version": "1.0.0"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/generate", response_model=GenerateResponse)
async def generate_with_seeds(request: GenerateRequest):
    try:
        gen = get_generator()
        
        print(f"Generating with seeds: {request.seeds}")
        print(f"Prompt: {request.prompt[:50]}...")
        print(f"Max new tokens: {request.max_new_tokens}")
        
        results: List[GenerationResult] = gen.generate_multiple_seeds(
            prompt=request.prompt,
            seeds=request.seeds,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
        )
        
        prompt_char_count = len(request.prompt)
        
        all_token_ids: dict = {}
        seed_results: List[SeedResult] = []
        
        for result in results:
            all_token_ids[result.seed] = result.token_ids
            
            token_spans_model = [
                TokenSpanModel(
                    token_id=span.token_id,
                    start=span.start,
                    end=span.end,
                    is_common=False
                )
                for span in result.token_spans
            ]
            
            seed_result = SeedResult(
                seed=result.seed,
                prompt=request.prompt,
                generated_text=result.generated_text,
                token_ids=result.token_ids,
                token_spans=token_spans_model,
                prompt_token_count=result.prompt_token_count,
                generated_token_count=result.generated_token_count,
                prompt_char_count=prompt_char_count,
            )
            seed_results.append(seed_result)
        
        comparison = TextAnalyzer.compare_multiple(
            all_token_ids=all_token_ids,
            prompt_token_count=results[0].prompt_token_count if results else 0
        )
        
        common_token_ids_list = list(comparison.common_token_ids)
        
        for seed_result in seed_results:
            for i, token_id in enumerate(seed_result.token_ids):
                if token_id in comparison.common_token_ids:
                    if i >= seed_result.prompt_token_count:
                        seed_result.token_spans[i].is_common = True
        
        pairwise_comparisons: List[PairwiseComparison] = []
        for pc in comparison.pairwise_comparisons:
            pairwise_comparisons.append(PairwiseComparison(
                seed1=pc.seed1,
                seed2=pc.seed2,
                lcs_length=pc.lcs_length,
                lcs_token_ids=pc.lcs_token_ids,
                similarity=pc.similarity,
                diff_ratio=pc.diff_ratio,
                different_tokens_count=pc.different_tokens_count,
            ))
        
        overall_stats = OverallStats(
            average_similarity=comparison.overall_stats['average_similarity'],
            average_diff_ratio=comparison.overall_stats['average_diff_ratio'],
            average_lcs_length=comparison.overall_stats['average_lcs_length'],
            max_tokens_generated=comparison.overall_stats['max_tokens_generated'],
            min_tokens_generated=comparison.overall_stats['min_tokens_generated'],
            number_of_seeds=comparison.overall_stats['number_of_seeds'],
        )
        
        return GenerateResponse(
            prompt=request.prompt,
            prompt_token_count=results[0].prompt_token_count if results else 0,
            prompt_char_count=prompt_char_count,
            results=seed_results,
            pairwise_comparisons=pairwise_comparisons,
            overall_stats=overall_stats,
            common_token_ids=common_token_ids_list,
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/default-seeds")
async def get_default_seeds():
    return {
        "default_seeds": [42, 1337, 2024, 8888, 9999, 12345, 98765],
        "default_prompt": "To be, or not to be, that is the question:",
        "default_max_tokens": 150,
        "default_temperature": 0.8,
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
