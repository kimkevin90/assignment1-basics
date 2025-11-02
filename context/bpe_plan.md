# BPE 토크나이저 구현 학습 계획

> 목표: 단계별 학습을 통해 BPE 토크나이저를 온전히 이해하고 구현하기

---

## 📋 전체 구조 개요

```
Phase 1: 기초 학습 (Unicode & UTF-8)
  ↓
Phase 2: BPE 알고리즘 이해
  ↓
Phase 3: BPE 학습 구현 (train_bpe)
  ↓
Phase 4: Tokenizer 구현 (encode/decode)
  ↓
Phase 5: 최적화 & 실험
```

---

## Phase 1: Unicode & UTF-8 기초 (문제: unicode1, unicode2)

### 📚 학습할 개념

1. **Unicode 코드포인트**
   - `ord()`: 문자 → 정수
   - `chr()`: 정수 → 문자
   - Null 문자(`chr(0)`)의 동작 이해

2. **UTF-8 인코딩**
   - 문자열 → 바이트 변환: `.encode("utf-8")`
   - 바이트 → 문자열 변환: `.decode("utf-8")`
   - 멀티바이트 문자 처리 (예: '牛', 'こんにちは')
   - 유효하지 않은 UTF-8 시퀀스 처리

### ✍️ 실습 과제

**unicode1 (1점)**
- (a) `chr(0)`이 반환하는 문자?
- (b) `__repr__()` vs 출력 표현 차이
- (c) 텍스트에서 나타날 때 영향

**unicode2 (3점)**
- (a) UTF-8 vs UTF-16/UTF-32 비교
- (b) 잘못된 디코딩 함수 분석:
  ```python
  def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
      return "".join([bytes([b]).decode("utf-8") for b in bytestring])
  ```
  - 왜 틀렸는지?
  - 반례 제시 (예: '牛'.encode('utf-8'))
- (c) 유효하지 않은 UTF-8 시퀀스 2바이트 예시

### 🎯 핵심 포인트
- **256개 바이트 어휘로 모든 텍스트 표현 가능** → OOV 문제 해결
- 멀티바이트 문자는 여러 바이트가 함께 디코딩되어야 함

---

## Phase 2: BPE 알고리즘 이해

### 📚 학습할 개념

1. **서브워드 토큰화의 필요성**
   - 바이트 레벨: 시퀀스 너무 긺 (10단어 → 50+ 토큰)
   - 단어 레벨: OOV 문제
   - BPE: 둘의 장점 결합

2. **BPE 학습 알고리즘 (핵심!)**

   **Step 1: 어휘 초기화**
   ```python
   vocab = {i: bytes([i]) for i in range(256)}  # 0-255
   vocab[256] = b'<|endoftext|>'  # 스페셜 토큰
   ```

   **Step 2: 전처리 토큰화 (Pre-tokenization)**
   ```python
   PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

   # "some text that i'll pre-tokenize"
   # → ['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
   ```

   **Step 3: 반복적 병합**
   - 모든 연속된 바이트 쌍의 빈도수 계산
   - 최빈 쌍 선택 (동점 시 사전순으로 큰 것)
   - 병합 수행 및 어휘에 추가
   - vocab_size 도달까지 반복

3. **구체적 예제 분석** (Stylized Example)

   **말뭉치:**
   ```
   low low low low low
   lower lower widest widest widest
   newest newest newest newest newest newest
   ```

   **전처리 후 빈도:**
   ```python
   {
       (b'l',b'o',b'w'): 5,
       (b'l',b'o',b'w',b'e',b'r'): 2,
       (b'w',b'i',b'd',b'e',b's',b't'): 3,
       (b'n',b'e',b'w',b'e',b's',b't'): 6
   }
   ```

   **병합 순서 추적:**
   1. `(b's', b't')` → 빈도 9
   2. `(b'e', b'st')` → 빈도 9
   3. `(b'o', b'w')` → 빈도 7
   4. `(b'l', b'ow')` → 빈도 7
   5. `(b'w', b'est')` → 빈도 9
   6. `(b'n', b'e')` → 빈도 6

### ✍️ 실습 과제

**손으로 BPE 병합 시뮬레이션**
1. 위 예제를 직접 추적하며 각 병합 단계의 빈도수 변화 계산
2. 동점 처리 규칙 이해:
   ```python
   max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])
   # → ('BA', 'A')
   ```

### 🎯 핵심 포인트
- **프리토큰 경계를 넘어서 병합 금지**
- **스페셜 토큰 경계를 넘어서 병합 금지**
- **동점 시 랜덤 선택 금지** (사전순으로 큰 것)

---

## Phase 3: BPE 학습 구현 (train_bpe) - 15점

### 📚 구현할 함수

```python
def train_bpe(input_path: str,
              vocab_size: int,
              special_tokens: list[str]) -> tuple:
    """
    Args:
        input_path: 학습 말뭉치 파일 경로
        vocab_size: 최종 어휘 크기
        special_tokens: 특수 토큰 리스트 (예: ['<|endoftext|>'])

    Returns:
        vocab: dict[int, bytes]  # 토큰 ID → 바이트
        merges: list[tuple[bytes, bytes]]  # 병합 순서
    """
```

### 🔨 구현 단계

**Step 1: 어휘 초기화**
```python
# 256 바이트 어휘
vocab = {i: bytes([i]) for i in range(256)}

# 스페셜 토큰 추가
next_id = 256
for special_token in special_tokens:
    vocab[next_id] = special_token.encode('utf-8')
    next_id += 1
```

**Step 2: 전처리 토큰화**
```python
import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# 중요: re.finditer 사용 (메모리 효율)
# 중요: 스페셜 토큰으로 먼저 분할 후 전처리

def pretokenize(text, special_tokens):
    # 1. 스페셜 토큰으로 분할
    segments = re.split('|'.join(map(re.escape, special_tokens)), text)

    # 2. 각 세그먼트를 전처리
    pretokens = []
    for segment in segments:
        for match in re.finditer(PAT, segment):
            pretokens.append(match.group())

    return pretokens
```

**Step 3: 프리토큰 빈도수 계산**
```python
from collections import Counter

def count_pretokens(input_path, special_tokens):
    """
    Returns:
        pretokens_freq: dict[tuple[bytes, ...], int]

    예: {(b'l', b'o', b'w'): 5, ...}
    """
    # 파일을 읽으면서 프리토큰을 바이트 튜플로 변환
    # 각 프리토큰의 빈도수 계산
```

**Step 4: 바이트 쌍 카운팅**
```python
def count_pairs(pretokens_freq):
    """
    Args:
        pretokens_freq: {(b'l', b'o', b'w'): 5, ...}

    Returns:
        pair_counts: {(b'l', b'o'): 5, (b'o', b'w'): 5, ...}
    """
    pair_counts = {}
    for token_tuple, freq in pretokens_freq.items():
        for i in range(len(token_tuple) - 1):
            pair = (token_tuple[i], token_tuple[i+1])
            pair_counts[pair] = pair_counts.get(pair, 0) + freq
    return pair_counts
```

**Step 5: 최빈 쌍 선택 (동점 처리 주의!)**
```python
def get_most_frequent_pair(pair_counts):
    """
    동점 시 사전순으로 큰 것 선택
    """
    return max(pair_counts.items(), key=lambda x: (x[1], x[0]))[0]
```

**Step 6: 병합 수행**
```python
def merge_pair(pretokens_freq, pair):
    """
    Args:
        pretokens_freq: {(b'l', b'o', b'w'): 5, ...}
        pair: (b'l', b'o')

    Returns:
        new_pretokens_freq: {(b'lo', b'w'): 5, ...}
    """
    new_freq = {}
    merged = pair[0] + pair[1]  # bytes 연결

    for token_tuple, freq in pretokens_freq.items():
        new_tuple = []
        i = 0
        while i < len(token_tuple):
            # 현재 위치에서 pair가 나타나는지 확인
            if i < len(token_tuple) - 1 and \
               token_tuple[i] == pair[0] and \
               token_tuple[i+1] == pair[1]:
                new_tuple.append(merged)
                i += 2
            else:
                new_tuple.append(token_tuple[i])
                i += 1
        new_freq[tuple(new_tuple)] = freq

    return new_freq
```

**Step 7: 메인 루프**
```python
def train_bpe(input_path, vocab_size, special_tokens):
    # 1. 어휘 초기화
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for st in special_tokens:
        vocab[next_id] = st.encode('utf-8')
        next_id += 1

    # 2. 프리토큰 빈도수 계산
    pretokens_freq = count_pretokens(input_path, special_tokens)

    # 3. 병합 리스트
    merges = []

    # 4. 메인 루프
    while len(vocab) < vocab_size:
        # 바이트 쌍 카운팅
        pair_counts = count_pairs(pretokens_freq)

        if not pair_counts:
            break

        # 최빈 쌍 선택
        best_pair = get_most_frequent_pair(pair_counts)

        # 병합 수행
        pretokens_freq = merge_pair(pretokens_freq, best_pair)

        # 어휘에 추가
        vocab[next_id] = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        next_id += 1

        # 진행 상황 출력 (선택사항)
        if len(vocab) % 100 == 0:
            print(f"Vocab size: {len(vocab)}")

    return vocab, merges
```

### ⚠️ 중요 제약사항

1. **스페셜 토큰 처리**
   - 전처리 전에 스페셜 토큰으로 텍스트 분할
   - 스페셜 토큰 경계를 넘는 병합 금지

2. **메모리 효율**
   - `re.findall` 대신 `re.finditer` 사용
   - 대용량 파일 처리 시 청크 단위로 읽기

3. **동점 처리**
   - 빈도수 같으면 사전순으로 큰 쌍 선택
   - `max(..., key=lambda x: (x[1], x[0]))` 사용

4. **병렬화**
   - 전처리는 병렬화 가능 (multiprocessing)
   - 병합 단계는 병렬화 금지

### 🧪 테스트

```bash
# adapters.py에 run_train_bpe 구현 후
uv run pytest tests/test_train_bpe.py
```

### 📊 실험 (train_bpe_tinystories) - 2점

**TinyStories 학습:**
- vocab_size = 10,000
- special_tokens = ['<|endoftext|>']
- 목표: ≤30분, ≤30GB RAM
- 힌트: 멀티프로세싱으로 2분 이내 가능

**분석 과제:**
- 학습 시간과 메모리 사용량?
- 가장 긴 토큰? 합리적인가?
- 프로파일링: 가장 시간이 많이 걸리는 부분?

---

## Phase 4: Tokenizer 구현 (encode/decode) - 15점

### 📚 구현할 클래스

```python
class Tokenizer:
    def __init__(self, vocab: dict[int, bytes],
                 merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None):
        """
        Args:
            vocab: {토큰_ID: 바이트}
            merges: BPE 병합 리스트 (순서대로)
            special_tokens: 특수 토큰 리스트
        """

    @classmethod
    def from_files(cls, vocab_filepath: str,
                   merges_filepath: str,
                   special_tokens: list[str] | None = None):
        """vocab/merges 파일에서 로드"""

    def encode(self, text: str) -> list[int]:
        """텍스트 → 토큰 ID 리스트"""

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """대용량 파일용 지연 평가 인코더"""

    def decode(self, ids: list[int]) -> str:
        """토큰 ID 리스트 → 텍스트"""
```

### 🔨 구현 단계

**Step 1: 초기화**
```python
def __init__(self, vocab, merges, special_tokens=None):
    self.vocab = vocab  # {id: bytes}
    self.merges = merges  # [(b'a', b'b'), ...]
    self.special_tokens = special_tokens or []

    # 역방향 매핑 생성 (bytes → id)
    self.vocab_inv = {v: k for k, v in vocab.items()}

    # 병합 순서 매핑 생성 (효율적 인코딩을 위해)
    # {(b'a', b'b'): 0, (b'ab', b'c'): 1, ...}
    self.merge_ranks = {pair: i for i, pair in enumerate(merges)}
```

**Step 2: 인코딩 (핵심!)**

```python
def encode(self, text: str) -> list[int]:
    """
    1. 스페셜 토큰 처리 (긴 것부터!)
    2. 전처리 토큰화
    3. 각 프리토큰에 BPE 병합 적용
    4. vocab에서 ID 조회
    """
    
    # 1. 스페셜 토큰으로 분할 (긴 것부터 매칭!)
    # 예: ["<|endoftext|>", "<|endoftext|><|endoftext|>"]
    # → 긴 토큰을 먼저 찾아야 올바르게 분할됨
    special_tokens_sorted = sorted(self.special_tokens, key=len, reverse=True)
    
    # 정규식으로 분할 (스페셜 토큰 보존)
    import regex as re
    pattern = '|'.join(map(re.escape, special_tokens_sorted))
    segments = re.split(f'({pattern})', text)
    
    # 2. 비-스페셜 토큰 부분만 전처리
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    all_ids = []
    for segment in segments:
        if segment in self.special_tokens:
            # 스페셜 토큰은 직접 ID 조회
            all_ids.append(self.vocab_inv[segment.encode('utf-8')])
        elif segment:  # 빈 문자열 제외
            # 전처리 토큰화
            for match in re.finditer(PAT, segment):
                pretoken = match.group()
                # 3. BPE 병합 적용
                ids = self._encode_pretoken(pretoken)
                all_ids.extend(ids)

    return all_ids
```

**이유**: 테스트에 겹치는 특수 토큰 케이스 있음. 긴 토큰을 먼저 매칭해야 정확함.

**Step 3: 프리토큰 인코딩 (BPE 병합 적용)**

```python
def _encode_pretoken(self, pretoken: str) -> list[int]:
    """
    단일 프리토큰에 BPE 병합을 적용
    
    최적화: 매 반복마다 최소 rank 쌍 하나만 찾아서 병합
    """
    # 1. UTF-8 바이트로 변환
    tokens = [bytes([b]) for b in pretoken.encode('utf-8')]
    
    # 2. 병합 가능한 쌍이 없을 때까지 반복
    while len(tokens) >= 2:
        # 최소 rank 쌍 찾기 (한 번에)
        min_rank = float('inf')
        min_idx = -1
        
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i+1])
            if pair in self.merge_ranks:
                rank = self.merge_ranks[pair]
                if rank < min_rank:
                    min_rank = rank
                    min_idx = i
        
        if min_idx == -1:
            break
        
        # 병합 수행 (한 번에)
        tokens = tokens[:min_idx] + \
                [tokens[min_idx] + tokens[min_idx+1]] + \
                tokens[min_idx+2:]
    
    # 3. 각 토큰을 vocab ID로 변환
    return [self.vocab_inv[token] for token in tokens]
```

**이유**: 계획의 방식은 매번 전체 쌍을 재탐색하여 비효율적. 한 번에 최소 rank만 찾아 병합.

**Step 4: 디코딩**

```python
def decode(self, ids: list[int]) -> str:
    """
    1. 각 ID를 vocab에서 바이트로 변환
    2. 바이트 연결
    3. UTF-8 디코딩 (errors='replace')
    """
    # 1-2. ID → bytes
    byte_sequence = b''.join([self.vocab[id] for id in ids])

    # 3. UTF-8 디코딩
    # errors='replace'로 잘못된 바이트는 U+FFFD(�)로 대체
    return byte_sequence.decode('utf-8', errors='replace')
```

**Step 5: 파일에서 로드**

```python
@classmethod
def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
    """
    실제 파일 형식:
    - vocab: JSON {"token_string": id, ...}
    - merges: 텍스트, 각 줄에 "token1 token2" (GPT-2 인코딩)
    
    주의: GPT-2는 바이트를 특수 유니코드로 매핑함
    tests/common.py의 gpt2_bytes_to_unicode() 참고
    """
    import json
    
    # GPT-2 바이트 디코더 (tests/common.py에서 가져오기)
    gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}
    
    # vocab 로드 (JSON)
    with open(vocab_filepath, 'r') as f:
        gpt2_vocab = json.load(f)
    
    vocab = {
        id: bytes([gpt2_byte_decoder[c] for c in token_str])
        for token_str, id in gpt2_vocab.items()
    }
    
    # merges 로드 (텍스트)
    merges = []
    with open(merges_filepath, 'r') as f:
        for line in f:
            if line.strip():
                token1, token2 = line.strip().split()
                merges.append((
                    bytes([gpt2_byte_decoder[c] for c in token1]),
                    bytes([gpt2_byte_decoder[c] for c in token2])
                ))
    
    return cls(vocab, merges, special_tokens)
```

**이유**: 실제 테스트 파일은 JSON과 GPT-2 인코딩을 사용. 계획의 hex 형식과 다름.

**Step 6: 스트리밍 인코딩**

```python
def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
    """
    대용량 파일용 지연 평가

    Args:
        iterable: 파일 핸들 등

    Yields:
        토큰 ID
    """
    for line in iterable:
        ids = self.encode(line)
        for id in ids:
            yield id
```

### ⚠️ 중요 제약사항

1. **스페셜 토큰 처리**
   - 인코딩 전에 스페셜 토큰 탐지 및 분할
   - 스페셜 토큰은 병합 없이 단일 토큰으로 처리

2. **프리토큰 경계**
   - 각 프리토큰 내부에서만 병합 적용
   - 프리토큰 경계를 넘는 병합 금지

3. **디코딩 오류 처리**
   - `errors='replace'` 사용 필수
   - 잘못된 바이트 시퀀스로 크래시 방지

4. **메모리 효율**
   - `encode_iterable`은 generator로 구현
   - 대용량 파일을 통째로 메모리에 올리지 말 것

### 🧪 테스트

```bash
# adapters.py에 get_tokenizer 구현 후
uv run pytest tests/test_tokenizer.py
```

### 📝 인코딩/디코딩 예제

```python
# 예제 vocab/merges
vocab = {
    0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't',
    6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'
}
merges = [
    (b't', b'h'),      # rank 0
    (b' ', b'c'),      # rank 1
    (b' ', b'a'),      # rank 2
    (b'th', b'e'),     # rank 3
    (b' a', b't')      # rank 4
]

# "the cat ate" 인코딩 과정:
#
# 전처리: ['the', ' cat', ' ate']
#
# 'the':
#   [b't', b'h', b'e']
#   → (b't', b'h') 병합 (rank 0)
#   → [b'th', b'e']
#   → (b'th', b'e') 병합 (rank 3)
#   → [b'the']
#   → [9]
#
# ' cat':
#   [b' ', b'c', b'a', b't']
#   → (b' ', b'c') 병합 (rank 1)
#   → [b' c', b'a', b't']
#   → [7, 1, 5]
#
# ' ate':
#   [b' ', b'a', b't', b'e']
#   → (b' ', b'a') 병합 (rank 2)
#   → [b' a', b't', b'e']
#   → (b' a', b't') 병합 (rank 4)
#   → [b' at', b'e']
#   → [10, 3]
#
# 최종: [9, 7, 1, 5, 10, 3]
```

---

## Phase 5: 최적화 & 실험

### 🚀 최적화 포인트

**1. 전처리 병렬화**
```python
from multiprocessing import Pool

def pretokenize_chunk(args):
    """청크를 전처리"""
    text_chunk, special_tokens = args
    # 전처리 로직
    return pretokens_freq

def train_bpe_parallel(input_path, vocab_size, special_tokens):
    # 1. 파일을 스페셜 토큰 경계에서 청크로 분할
    # 2. 각 청크를 병렬로 전처리
    with Pool() as pool:
        chunk_freqs = pool.map(pretokenize_chunk, chunks)

    # 3. 빈도수 병합
    # 4. BPE 병합 (순차적)
```

**2. 병합 증분 업데이트**
```python
# ❌ 나이브: 매 병합마다 전체 순회
def count_pairs(pretokens_freq):  # O(N)
    ...

# ✅ 최적화: 변경된 부분만 업데이트
def update_pair_counts(pair_counts, old_tokens, new_tokens):
    # 이전 쌍 제거
    for i in range(len(old_tokens) - 1):
        pair = (old_tokens[i], old_tokens[i+1])
        pair_counts[pair] -= 1

    # 새 쌍 추가
    for i in range(len(new_tokens) - 1):
        pair = (new_tokens[i], new_tokens[i+1])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
```

**3. 메모리 매핑**
```python
import mmap

def read_large_file(filepath):
    with open(filepath, 'r') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            # 청크 단위로 읽기
            for chunk in iter_chunks(mm):
                yield chunk
```

### 📊 실험 과제

**tokenizer_experiments (4점)**

**(a) 압축률 측정**
- TinyStories와 OWT에서 각 10개 문서 샘플링
- 각 토크나이저로 인코딩
- bytes/token 비율 계산

**(b) 크로스 데이터셋 테스트**
- OWT 샘플을 TinyStories 토크나이저로 인코딩
- 압축률 비교 및 정성적 분석

**(c) 처리량 추정**
- bytes/second 측정
- Pile 데이터셋(825GB) 토큰화 시간 예측

**(d) 데이터셋 인코딩 및 저장**
- 학습/검증 데이터셋을 토큰 ID로 변환
- NumPy 배열로 직렬화 (dtype=uint16)
- 질문: uint16이 적절한 이유?
  - 답: vocab_size ≤ 65,536이므로 uint16(0-65535)로 충분

---

## 🎯 학습 체크리스트

### Phase 1: 기초
- [ ] `ord()`, `chr()` 이해
- [ ] UTF-8 인코딩/디코딩 이해
- [ ] 멀티바이트 문자 처리 이해
- [ ] unicode1, unicode2 문제 해결

### Phase 2: 알고리즘
- [ ] BPE 알고리즘 순서 이해
- [ ] 전처리 토큰화 이해 (정규식 패턴)
- [ ] 병합 과정 손으로 시뮬레이션
- [ ] 동점 처리 규칙 이해

### Phase 3: 학습 구현
- [ ] 어휘 초기화 구현
- [ ] 전처리 토큰화 구현
- [ ] 바이트 쌍 카운팅 구현
- [ ] 병합 로직 구현
- [ ] 스페셜 토큰 처리 구현
- [ ] test_train_bpe.py 통과
- [ ] TinyStories 학습 실험

### Phase 4: 토크나이저
- [ ] Tokenizer 클래스 초기화
- [ ] encode 메서드 구현
- [ ] _encode_pretoken 구현 (핵심!)
- [ ] decode 메서드 구현
- [ ] from_files 구현
- [ ] encode_iterable 구현
- [ ] test_tokenizer.py 통과

### Phase 5: 최적화
- [ ] 전처리 병렬화 구현
- [ ] 병합 증분 업데이트 최적화
- [ ] 프로파일링 실험
- [ ] 압축률 측정 실험
- [ ] 처리량 측정 실험

---

## 📌 핵심 제약사항 요약

### ❌ 절대 하지 말 것

1. **고수준 PyTorch 모듈 사용 금지**
   - `torch.nn`, `torch.nn.functional`, `torch.optim` 사용 금지
   - 예외: `nn.Parameter`, 컨테이너 클래스

2. **경계 넘는 병합 금지**
   - 프리토큰 경계 넘기 금지
   - 문서 경계(<|endoftext|>) 넘기 금지
   - 스페셜 토큰 경계 넘기 금지

3. **동점 시 랜덤 선택 금지**
   - 반드시 사전순으로 큰 것 선택

4. **병합 단계 병렬화 금지**
   - BPE 병합은 순차적으로만

5. **메모리에 전체 파일 로드 금지**
   - `re.findall` 대신 `re.finditer`
   - 스트리밍 방식 사용

### ✅ 반드시 할 것

1. **정규식 기반 전처리 사용**
   ```python
   PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
   ```

2. **스페셜 토큰 우선 처리**
   - 전처리 전에 스페셜 토큰으로 분할

3. **디코딩 오류 처리**
   ```python
   byte_sequence.decode('utf-8', errors='replace')
   ```

4. **전처리 병렬화**
   - multiprocessing 사용
   - 스페셜 토큰 경계에서만 청크 분할

---

## 📚 참고 자료

- GPT-2 BPE: https://github.com/openai/gpt-2/blob/master/src/encoder.py
- `regex` 라이브러리: https://pypi.org/project/regex/
- Python multiprocessing: https://docs.python.org/3/library/multiprocessing.html

---

## 💡 학습 팁

1. **단계별로 진행**: 각 Phase를 완전히 이해한 후 다음으로
2. **손으로 시뮬레이션**: 알고리즘을 손으로 추적하며 이해
3. **작은 예제부터**: 간단한 말뭉치로 먼저 테스트
4. **테스트 주도**: 각 함수를 작성한 후 즉시 테스트
5. **프로파일링**: 최적화 전에 병목 지점 확인

---

**시작 전 질문:**
- 각 Phase의 개념을 이해했는가?
- 제약사항을 숙지했는가?
- 구현 순서가 명확한가?

**막힐 때:**
1. 문서의 예제 다시 읽기
2. 손으로 알고리즘 시뮬레이션
3. 작은 테스트 케이스로 디버깅
4. 필요시 질문하기 (개념/저수준 구현)
