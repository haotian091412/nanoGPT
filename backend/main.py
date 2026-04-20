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

from generator import GPT2Generator, GenerationResult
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


class SeedResult(BaseModel):
    seed: int
    prompt: str
    generated_text: str
    tokens: List[str]
    token_ids: List[int]
    prompt_token_count: int
    generated_token_count: int


class PairwiseComparison(BaseModel):
    seed1: int
    seed2: int
    lcs_length: int
    lcs_tokens: List[str]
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
    prompt_tokens: List[str]
    prompt_token_count: int
    results: List[SeedResult]
    pairwise_comparisons: List[PairwiseComparison]
    overall_stats: OverallStats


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
        
        prompt_tokens = gen.tokenize_with_surfaces(request.prompt)
        prompt_token_count = len(prompt_tokens)
        
        seed_results: List[SeedResult] = []
        all_tokens: dict = {}
        
        for result in results:
            generated_only_tokens = result.tokens[prompt_token_count:] if prompt_token_count < len(result.tokens) else []
            
            seed_result = SeedResult(
                seed=result.seed,
                prompt=request.prompt,
                generated_text=result.generated_text,
                tokens=result.tokens,
                token_ids=result.token_ids,
                prompt_token_count=prompt_token_count,
                generated_token_count=len(generated_only_tokens),
            )
            seed_results.append(seed_result)
            all_tokens[result.seed] = result.tokens
        
        comparison = TextAnalyzer.compare_multiple(
            all_tokens=all_tokens,
            prompt_tokens=prompt_tokens
        )
        
        pairwise_comparisons: List[PairwiseComparison] = []
        for pc in comparison.pairwise_comparisons:
            pairwise_comparisons.append(PairwiseComparison(
                seed1=pc.seed1,
                seed2=pc.seed2,
                lcs_length=pc.lcs_length,
                lcs_tokens=pc.lcs_tokens,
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
            prompt_tokens=prompt_tokens,
            prompt_token_count=prompt_token_count,
            results=seed_results,
            pairwise_comparisons=pairwise_comparisons,
            overall_stats=overall_stats,
        )
        
    except Exception as e:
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
