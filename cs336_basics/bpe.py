"""BPE 토크나이저 구현"""

from collections import defaultdict
from typing import Iterator, Iterable
import regex as re


# GPT-2 정규식 패턴
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    BPE 토크나이저 학습
    
    Args:
        input_path: 학습 말뭉치 파일 경로
        vocab_size: 최종 어휘 크기
        special_tokens: 특수 토큰 리스트
    
    Returns:
        vocab: {토큰_ID: 바이트}
        merges: [(바이트1, 바이트2), ...] 병합 순서
    """
    # 1. 어휘 초기화 (256 바이트)
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    
    # 2. 특수 토큰 추가
    for token in special_tokens:
        vocab[next_id] = token.encode('utf-8')
        next_id += 1
    
    # 3. 프리토큰 빈도수 계산
    # TODO: 구현
    
    # 4. BPE 병합
    merges = []
    # TODO: 구현
    
    return vocab, merges


class Tokenizer:
    """BPE 토크나이저"""
    
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None
    ):
        """
        Args:
            vocab: {토큰_ID: 바이트}
            merges: BPE 병합 리스트 (순서대로)
            special_tokens: 특수 토큰 리스트
        """
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        
        # 역방향 매핑
        self.vocab_inv = {v: k for k, v in vocab.items()}
        
        # 병합 순서 매핑
        self.merge_ranks = {pair: i for i, pair in enumerate(merges)}
    
    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None
    ):
        """vocab/merges 파일에서 로드"""
        # TODO: 구현
        pass
    
    def encode(self, text: str) -> list[int]:
        """텍스트 → 토큰 ID 리스트"""
        # TODO: 구현
        pass
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """대용량 파일용 지연 평가 인코더"""
        # TODO: 구현
        pass
    
    def decode(self, ids: list[int]) -> str:
        """토큰 ID 리스트 → 텍스트"""
        byte_sequence = b''.join([self.vocab[id] for id in ids])
        return byte_sequence.decode('utf-8', errors='replace')
    
    def _encode_pretoken(self, pretoken: str) -> list[int]:
        """단일 프리토큰에 BPE 병합 적용"""
        # TODO: 구현
        pass
