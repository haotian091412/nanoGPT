"""
RAG (Retrieval-Augmented Generation) 实现
集成 FAISS 向量数据库
"""

import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("WARNING: FAISS not installed. RAG functionality will be limited.")


@dataclass
class RAGConfig:
    embedding_dim: int = 768
    index_type: str = 'Flat'
    nlist: int = 100
    nprobe: int = 10
    top_k: int = 5
    similarity_threshold: float = 0.0
    use_gpu: bool = False


class RAGRetriever:
    """
    RAG 检索器：使用 FAISS 进行向量相似度检索
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is required for RAGRetriever. Please install faiss-cpu or faiss-gpu.")
        
        self.config = config or RAGConfig()
        self.index = None
        self.documents = []
        self.doc_embeddings = []
        self.device = 'cuda' if self.config.use_gpu and torch.cuda.is_available() else 'cpu'
        
        self._initialize_index()
    
    def _initialize_index(self):
        if self.config.index_type == 'Flat':
            self.index = faiss.IndexFlatIP(self.config.embedding_dim)
        elif self.config.index_type == 'IVFFlat':
            quantizer = faiss.IndexFlatIP(self.config.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.config.embedding_dim, self.config.nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.nprobe = self.config.nprobe
        elif self.config.index_type == 'IVFPQ':
            quantizer = faiss.IndexFlatIP(self.config.embedding_dim)
            m = 8
            bits = 8
            self.index = faiss.IndexIVFPQ(quantizer, self.config.embedding_dim, self.config.nlist, m, bits)
            self.index.nprobe = self.config.nprobe
        else:
            self.index = faiss.IndexFlatIP(self.config.embedding_dim)
        
        if self.config.use_gpu and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
    
    def add_documents(self, documents: List[str], embeddings: Optional[torch.Tensor] = None, 
                       embedding_model: Optional[Any] = None):
        """
        添加文档到索引
        
        Args:
            documents: 文档列表
            embeddings: 文档的嵌入向量，形状为 (n_docs, embedding_dim)
            embedding_model: 如果没有提供 embeddings，使用此模型生成
        """
        if embeddings is None:
            if embedding_model is None:
                raise ValueError("Either embeddings or embedding_model must be provided.")
            embeddings = self._encode_documents(documents, embedding_model)
        
        if len(embeddings.shape) == 1:
            embeddings = embeddings.unsqueeze(0)
        
        embeddings_np = embeddings.cpu().numpy()
        
        if self.config.index_type != 'Flat' and not self.index.is_trained:
            self.index.train(embeddings_np)
        
        self.index.add(embeddings_np)
        
        self.documents.extend(documents)
        if isinstance(self.doc_embeddings, list):
            self.doc_embeddings = embeddings
        else:
            self.doc_embeddings = torch.cat([self.doc_embeddings, embeddings], dim=0)
    
    def _encode_documents(self, documents: List[str], embedding_model: Any) -> torch.Tensor:
        """
        使用嵌入模型编码文档
        这里假设 embedding_model 有一个 encode 方法
        """
        if hasattr(embedding_model, 'encode'):
            return embedding_model.encode(documents, convert_to_tensor=True)
        else:
            raise NotImplementedError("Custom embedding models require a 'encode' method.")
    
    def retrieve(self, 
                 query: str, 
                 query_embedding: Optional[torch.Tensor] = None,
                 embedding_model: Optional[Any] = None,
                 top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        检索与查询相关的文档
        
        Returns:
            列表，每个元素包含: document, score, index
        """
        if query_embedding is None:
            if embedding_model is None:
                raise ValueError("Either query_embedding or embedding_model must be provided.")
            query_embedding = self._encode_documents([query], embedding_model)
        
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.unsqueeze(0)
        
        query_embedding = F.normalize(query_embedding, p=2, dim=-1)
        
        top_k = top_k or self.config.top_k
        top_k = min(top_k, len(self.documents))
        
        if top_k == 0:
            return []
        
        scores_np, indices_np = self.index.search(query_embedding.cpu().numpy(), top_k)
        
        results = []
        for i in range(top_k):
            idx = int(indices_np[0, i])
            score = float(scores_np[0, i])
            if score >= self.config.similarity_threshold:
                results.append({
                    'document': self.documents[idx],
                    'score': score,
                    'index': idx
                })
        
        return results
    
    def retrieve_batch(self,
                       queries: List[str],
                       query_embeddings: Optional[torch.Tensor] = None,
                       embedding_model: Optional[Any] = None,
                       top_k: Optional[int] = None) -> List[List[Dict[str, Any]]]:
        """
        批量检索
        """
        if query_embeddings is None:
            if embedding_model is None:
                raise ValueError("Either query_embeddings or embedding_model must be provided.")
            query_embeddings = self._encode_documents(queries, embedding_model)
        
        if len(query_embeddings.shape) == 1:
            query_embeddings = query_embeddings.unsqueeze(0)
        
        query_embeddings = F.normalize(query_embeddings, p=2, dim=-1)
        
        top_k = top_k or self.config.top_k
        top_k = min(top_k, len(self.documents))
        
        if top_k == 0:
            return [[] for _ in queries]
        
        scores_np, indices_np = self.index.search(query_embeddings.cpu().numpy(), top_k)
        
        all_results = []
        for batch_idx in range(len(queries)):
            results = []
            for i in range(top_k):
                idx = int(indices_np[batch_idx, i])
                score = float(scores_np[batch_idx, i])
                if score >= self.config.similarity_threshold:
                    results.append({
                        'document': self.documents[idx],
                        'score': score,
                        'index': idx
                    })
            all_results.append(results)
        
        return all_results
    
    def save_index(self, path: str):
        """
        保存索引到文件
        """
        if self.config.use_gpu:
            index_cpu = faiss.index_gpu_to_cpu(self.index)
            faiss.write_index(index_cpu, path)
        else:
            faiss.write_index(self.index, path)
    
    def load_index(self, path: str, documents: Optional[List[str]] = None):
        """
        从文件加载索引
        """
        self.index = faiss.read_index(path)
        
        if self.config.use_gpu and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
        
        if documents is not None:
            self.documents = documents


class SimpleEmbeddingModel:
    """
    简单的嵌入模型包装器
    可以使用 GPT 模型的 token embedding 或 hidden state 作为嵌入
    """
    
    def __init__(self, gpt_model, use_last_hidden: bool = True, layer_idx: int = -1):
        """
        Args:
            gpt_model: GPT 模型实例
            use_last_hidden: 如果为 True，使用最后一层的 hidden state，否则使用 token embedding
            layer_idx: 使用哪一层的 hidden state（仅当 use_last_hidden=False 时有效）
        """
        self.model = gpt_model
        self.use_last_hidden = use_last_hidden
        self.layer_idx = layer_idx
        self.embedding_dim = gpt_model.config.n_embd
    
    @torch.no_grad()
    def encode(self, texts: List[str], tokenizer: Optional[Any] = None, 
               convert_to_tensor: bool = True, max_length: int = 512) -> torch.Tensor:
        """
        编码文本为向量
        
        Args:
            texts: 文本列表
            tokenizer: 分词器，如果为 None，假设 texts 已经是 token ids
            convert_to_tensor: 是否转换为 tensor
            max_length: 最大序列长度
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        
        if tokenizer is not None:
            all_embeddings = []
            for text in texts:
                tokens = tokenizer.encode(text, return_tensors='pt').to(device)
                if tokens.size(1) > max_length:
                    tokens = tokens[:, :max_length]
                
                if self.use_last_hidden:
                    x = self.model.transformer.wte(tokens)
                    pos = torch.arange(0, tokens.size(1), dtype=torch.long, device=device)
                    x = x + self.model.transformer.wpe(pos)
                    x = self.model.transformer.drop(x)
                    
                    for i, block in enumerate(self.model.transformer.h):
                        x = block(x)
                        if i == self.layer_idx or (self.layer_idx == -1 and i == len(self.model.transformer.h) - 1):
                            break
                    
                    x = self.model.transformer.ln_f(x)
                    embedding = x.mean(dim=1)
                else:
                    tok_emb = self.model.transformer.wte(tokens)
                    embedding = tok_emb.mean(dim=1)
                
                all_embeddings.append(embedding.cpu())
            
            embeddings = torch.cat(all_embeddings, dim=0)
        else:
            if isinstance(texts, torch.Tensor):
                tokens = texts.to(device)
            else:
                tokens = torch.tensor(texts, dtype=torch.long, device=device)
            
            if self.use_last_hidden:
                x = self.model.transformer.wte(tokens)
                pos = torch.arange(0, tokens.size(1), dtype=torch.long, device=device)
                x = x + self.model.transformer.wpe(pos)
                x = self.model.transformer.drop(x)
                
                for i, block in enumerate(self.model.transformer.h):
                    x = block(x)
                    if i == self.layer_idx or (self.layer_idx == -1 and i == len(self.model.transformer.h) - 1):
                        break
                
                x = self.model.transformer.ln_f(x)
                embeddings = x.mean(dim=1)
            else:
                tok_emb = self.model.transformer.wte(tokens)
                embeddings = tok_emb.mean(dim=1)
            
            embeddings = embeddings.cpu()
        
        if not convert_to_tensor:
            return embeddings.numpy()
        
        return embeddings


class RAGPipeline:
    """
    完整的 RAG 管道：检索 + 生成
    """
    
    def __init__(self, 
                 retriever: RAGRetriever,
                 generator: Any,
                 embedding_model: Any,
                 tokenizer: Optional[Any] = None):
        """
        Args:
            retriever: 检索器
            generator: 生成模型（GPT）
            embedding_model: 用于编码查询和文档的嵌入模型
            tokenizer: 分词器
        """
        self.retriever = retriever
        self.generator = generator
        self.embedding_model = embedding_model
        self.tokenizer = tokenizer
    
    def _build_prompt(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        构建包含检索信息的提示
        """
        if not retrieved_docs:
            return query
        
        context = "\n\n".join([f"文档 {i+1}: {doc['document']}" for i, doc in enumerate(retrieved_docs)])
        
        prompt = f"基于以下相关文档回答问题：\n\n{context}\n\n问题: {query}\n\n回答:"
        
        return prompt
    
    def generate(self, 
                query: str,
                top_k: Optional[int] = None,
                max_new_tokens: int = 100,
                temperature: float = 1.0,
                top_k_gen: Optional[int] = None) -> Dict[str, Any]:
        """
        执行 RAG 生成
        
        Args:
            query: 用户查询
            top_k: 检索的文档数量
            max_new_tokens: 生成的最大 token 数
            temperature: 生成温度
            top_k_gen: 生成时的 top_k
        
        Returns:
            包含生成结果、检索到的文档等信息的字典
        """
        retrieved_docs = self.retriever.retrieve(
            query=query,
            embedding_model=self.embedding_model,
            top_k=top_k
        )
        
        prompt = self._build_prompt(query, retrieved_docs)
        
        if self.tokenizer is not None:
            input_ids = self.tokenizer.encode(prompt, return_tensors='pt')
            input_ids = input_ids.to(next(self.generator.parameters()).device)
        else:
            raise ValueError("Tokenizer is required for text input.")
        
        self.generator.eval()
        with torch.no_grad():
            output_ids = self.generator.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k_gen
            )
        
        if self.tokenizer is not None:
            generated_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        else:
            generated_text = output_ids
        
        return {
            'query': query,
            'prompt': prompt,
            'retrieved_documents': retrieved_docs,
            'generated_text': generated_text,
            'input_ids': input_ids,
            'output_ids': output_ids
        }
    
    def generate_batch(self,
                       queries: List[str],
                       top_k: Optional[int] = None,
                       max_new_tokens: int = 100,
                       temperature: float = 1.0,
                       top_k_gen: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        批量生成
        """
        results = []
        for query in queries:
            result = self.generate(
                query=query,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k_gen=top_k_gen
            )
            results.append(result)
        return results
