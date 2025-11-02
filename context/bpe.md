좋아, **BPE 토크나이저 구현에서 “제약/하지 말아야 할 것”**만 깔끔하게 정리해줄게. (문서 원문 근거를 각 항목 끝에 달았어)

공통(과제 전반) 금지/제약
	•	고수준 PyTorch 모듈 사용 금지: torch.nn, torch.nn.functional, torch.optim의 정의는 원칙적으로 쓰지 않음. 예외는 nn.Parameter, 컨테이너 클래스(Module, ModuleList, Sequential 등), torch.optim.Optimizer 기반 클래스만 허용.  ￼
	•	테스트 파일 수정 금지, adapters.py에는 “실제 로직” 넣지 말 것(단순 호출 연결만).  ￼
	•	AI 도구 사용 제한: 개념/저수준 코딩 질문은 OK, 문제 해결 자체를 맡기면 안 됨. IDE의 AI 자동완성은 가급적 꺼둘 것.  ￼

BPE 훈련/인코딩 제약 및 “하지 말 것”
	•	문서 경계/스페셜 토큰 경계 넘는 병합 금지:
	•	프리토큰 경계(단어 조각 경계) 넘어서 병합하지 않음.  ￼
	•	문서 경계(<|endoftext|>)를 가로지르는 병합 금지. 병렬 프리토크나이즈 시에도 청크는 반드시 스페셜 토큰 시작에서 자를 것.  ￼
	•	프리토크나이즈 전에 스페셜 토큰을 본문에서 제거/분할하고, 그 경계를 넘어 병합하지 않도록 처리할 것.  ￼
	•	프리토크나이즈 방식 제한: 단순 공백 분할 금지. 문서가 제시한 정규식 기반 프리토크나이저 사용 권장. 구현 시 re.findall로 전부 메모리에 담지 말고 re.finditer로 순회(대용량 메모리 폭주 방지).  ￼  ￼
	•	스페셜 토큰 처리 규칙:
	•	TinyStories의 <|endoftext|>는 스페셜 토큰으로 어휘에 추가하고, BPE 병합 적용 이전에 특수 처리(경계 분할).  ￼
	•	스페셜 토큰 자체를 쪼개거나 병합 대상으로 삼지 말 것(경계 분리 요구).  ￼
	•	타이브레이커 임의 선택 금지: 병합할 쌍 빈도가 동률이면 사전식으로 더 큰(pair) 쪽을 선택(랜덤 금지).  ￼
	•	병합 단계의 병렬화 금지: BPE 훈련에서 병합 카운트 갱신은 캐싱/증분 갱신으로 최적화하되, 파이썬 병렬화는 적용하지 말 것(병렬화 비적용 구간).  ￼
	•	인코더 동작 제약:
	•	인코딩 시 각 프리토큰 내부에서만 병합 적용(경계 넘지 않음).  ￼
	•	스트리밍 인코딩: encode_iterable은 게으른(generator) 형태로, 대용량 파일을 통째로 메모리에 올리지 말 것.  ￼
	•	디코더 동작 제약: 입력 ID가 항상 올바른 UTF-8을 만드는 게 아니므로, bytes.decode(errors='replace')로 복구 문자(U+FFFD) 치환; 디코딩 오류로 크래시나 예외를 내지 말 것.  ￼



# BPE 토크나이저 구현 상세 가이드 (Section 2 전체)

## 📚 Section 2.1: Unicode 기초 이해

### Unicode 문자 변환
- `ord()`: 문자 → 코드포인트 (정수)
- `chr()`: 코드포인트 → 문자

```python
>>> ord('牛')  # 29275
>>> chr(29275)  # '牛'
>>> chr(0)  # Null 문자 ('\x00')
```

### 문제 (unicode1) - 1점
**(a)** `chr(0)`이 반환하는 Unicode 문자는?
**(b)** 이 문자의 `__repr__()`과 출력 표현의 차이는?
**(c)** 텍스트에서 이 문자가 나타나면 어떻게 되는지 설명

---

## 📚 Section 2.2: Unicode 인코딩

### UTF-8 인코딩의 핵심

```python
>>> test_string = "hello! こんにちは!"
>>> utf8_encoded = test_string.encode("utf-8")
>>> print(utf8_encoded)
b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'

>>> list(utf8_encoded)  # 바이트 값들 (0-255)
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, ...]

>>> len(test_string)  # 13 (문자 수)
>>> len(utf8_encoded)  # 23 (바이트 수)
```

**핵심**: 
- Unicode 코드포인트 (0-154,997) → UTF-8 바이트 (0-255)
- 256개 바이트 어휘로 모든 텍스트 표현 가능 (OOV 문제 없음)

### 문제 (unicode2) - 3점

**(a)** UTF-8을 UTF-16/UTF-32보다 선호하는 이유는?

**(b)** 다음 함수가 왜 틀렸는지 + 반례 제시:
```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```
**힌트**: 멀티바이트 문자 처리 문제

**(c)** 유효하지 않은 UTF-8 시퀀스 2바이트 예시 + 설명

---

## 📚 Section 2.3: 서브워드 토큰화 개념

### 문제점
- **바이트 레벨**: 시퀀스가 너무 길어짐 (10단어 → 50+ 토큰)
- **단어 레벨**: OOV 문제

### BPE 솔루션
- 256 바이트 어휘 시작
- 자주 나타나는 바이트 쌍을 반복적으로 병합
- 최종 어휘 크기 = 256 + 병합 횟수

---

## 📚 Section 2.4: BPE 학습 알고리즘 (핵심!)

### Step 1: 어휘 초기화
```python
vocab = {i: bytes([i]) for i in range(256)}  # 0-255
# 특수 토큰 추가
vocab[256] = b'<|endoftext|>'
```

### Step 2: 전처리 토큰화 (Pre-tokenization)

**GPT-2 정규식 패턴 사용**:
```python
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

import regex as re
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
```

**중요 규칙**:
1. `re.finditer` 사용 (메모리 효율)
2. **특수 토큰 제거 후** 전처리 실행
3. 특수 토큰 경계에서 분할 (문서 경계 보존)

```python
# 특수 토큰으로 먼저 분할
segments = re.split(r'<\|endoftext\|>', text)
# 각 세그먼트를 개별적으로 전처리
for segment in segments:
    pretokens = re.finditer(PAT, segment)
```

### Step 3: BPE 병합 계산

**알고리즘**:
```python
# 1. 전처리된 토큰과 빈도수
pretokens_freq = {
    (b'l', b'o', b'w'): 5,
    (b'l', b'o', b'w', b'e', b'r'): 2,
    # ...
}

# 2. 바이트 쌍 카운팅
while len(vocab) < vocab_size:
    # 모든 연속된 바이트 쌍의 빈도수 계산
    pair_counts = count_adjacent_pairs(pretokens_freq)
    
    # 3. 가장 빈번한 쌍 선택
    # 동점 시 사전순으로 큰 것 선택
    most_frequent_pair = max(pair_counts.items(), 
                             key=lambda x: (x[1], x[0]))
    
    # 4. 병합 수행
    merge_pair_in_pretokens(most_frequent_pair)
    
    # 5. 어휘에 추가
    vocab[next_id] = most_frequent_pair[0] + most_frequent_pair[1]
    merges.append(most_frequent_pair)
```

**동점 처리 규칙**:
```python
>>> max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])
('BA', 'A')  # 사전순으로 가장 큰 것
```

**중요 최적화**:
- ❌ 나이브: 매 병합마다 전체 순회
- ✅ 최적화: 변경된 쌍만 증분 업데이트

### 병합 예시 (Stylized Example)

**말뭉치**:
```
low low low low low
lower lower widest widest widest  
newest newest newest newest newest newest
```

**전처리 후 빈도**:
```python
{
    (b'l',b'o',b'w'): 5,
    (b'l',b'o',b'w',b'e',b'r'): 2,
    (b'w',b'i',b'd',b'e',b's',b't'): 3,
    (b'n',b'e',b'w',b'e',b's',b't'): 6
}
```

**병합 순서**:
1. `('s','t')` → 빈도 9, `('e','s')`도 9지만 사전순으로 `st` 선택
2. `('e','st')` → 빈도 9
3. `('o','w')` → 빈도 7
4. `('l','ow')` → 빈도 7
5. `('w','est')` → 빈도 9
6. `('n','e')` → 빈도 6

**최종 어휘 (6번 병합)**:
```
[<|endoftext|>, [256개 바이트], st, est, ow, low, west, ne]
```

**토큰화 예시**:
- `newest` → `[ne, west]`

---

## 📚 Section 2.5: BPE 학습 구현 세부사항

### 병렬화 (Parallelization)

**전처리 병렬화**:
```python
# multiprocessing 사용
# 청크는 <|endoftext|> 경계에서만 분할
# 제공된 starter code 사용 가능:
# cs336_basics/pretokenization_example.py
```

**청크 분할 규칙**:
- 특수 토큰 경계에서만 분할
- 문서 경계를 넘는 병합 방지
- 각 프로세스가 독립적으로 처리

### 특수 토큰 처리 순서

```python
# 1. 특수 토큰으로 분할
chunks = re.split("|".join(map(re.escape, special_tokens)), corpus)

# 2. 각 청크 전처리
for chunk in chunks:
    pretokens = re.finditer(PAT, chunk)
    
# 3. BPE 병합 (특수 토큰 경계 넘지 않음)
```

### 문제 (train_bpe) - 15점

**함수 시그니처**:
```python
def train_bpe(input_path: str, 
              vocab_size: int,
              special_tokens: list[str]) -> tuple:
    """
    Returns:
        vocab: dict[int, bytes]  # 토큰 ID → 바이트
        merges: list[tuple[bytes, bytes]]  # 병합 순서
    """
    pass
```

**테스트**: `adapters.run_train_bpe` 구현 후
```bash
uv run pytest tests/test_train_bpe.py
```

---

## 📚 Section 2.5: 실험

### 문제 (train_bpe_tinystories) - 2점

**(a)** TinyStories 학습:
- vocab_size = 10,000
- 특수 토큰: `<|endoftext|>`
- 리소스: ≤30분, ≤30GB RAM
- **힌트**: 멀티프로세싱으로 2분 이내 가능

**질문**:
- 학습 시간과 메모리?
- 가장 긴 토큰? 합리적인가?

**(b)** 프로파일링:
- 가장 시간이 많이 걸리는 부분?

### 문제 (train_bpe_expts_owt) - 2점

**(a)** OpenWebText 학습:
- vocab_size = 32,000
- 리소스: ≤12시간, ≤100GB RAM

**질문**:
- 가장 긴 토큰?

**(b)** TinyStories vs OpenWebText 토크나이저 비교

---

## 📚 Section 2.6: 인코딩/디코딩

### 2.6.1 텍스트 인코딩

**Step 1: 전처리**
```python
text = "the cat ate"
pretokens = ['the', ' cat', ' ate']  # regex로 분할
```

**Step 2: 병합 적용**

```python
# 예: 'the' → [b't', b'h', b'e']
# 학습된 병합 순서대로 적용:
# 1. (b't', b'h') → [b'th', b'e']
# 2. (b'th', b'e') → [b'the']
# 
# 최종: [9] (vocab에서 b'the'의 ID)
```

**전체 예시**:
```python
vocab = {
    0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't',
    6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'
}
merges = [(b't', b'h'), (b' ', b'c'), (b' ', b'a'), 
          (b'th', b'e'), (b' a', b't')]

"the cat ate" → [9, 7, 1, 5, 10, 3]
```

**특수 토큰 처리**:
- 인코딩 전에 특수 토큰 탐지
- 분할 없이 단일 토큰으로 처리

**메모리 효율성**:
- 대용량 파일은 청크 단위 처리
- 토큰이 청크 경계를 넘지 않도록 주의
- `encode_iterable()` 메서드로 지연 평가

### 2.6.2 텍스트 디코딩

```python
def decode(ids: list[int]) -> str:
    # 1. 각 ID를 vocab에서 바이트로 변환
    byte_sequence = b''.join([vocab[id] for id in ids])
    
    # 2. UTF-8로 디코딩
    # errors='replace'로 잘못된 바이트는 U+FFFD로 대체
    return byte_sequence.decode('utf-8', errors='replace')
```

---

## 📚 Section 2.6: Tokenizer 클래스 구현

### 문제 (tokenizer) - 15점

**클래스 인터페이스**:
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
        pass
    
    @classmethod
    def from_files(cls, vocab_filepath: str,
                   merges_filepath: str,
                   special_tokens: list[str] | None = None):
        """직렬화된 vocab/merges 파일에서 로드"""
        pass
    
    def encode(self, text: str) -> list[int]:
        """텍스트 → 토큰 ID 리스트"""
        pass
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        대용량 파일용 지연 평가 인코더
        
        Args:
            iterable: 파일 핸들 등
        Yields:
            토큰 ID
        """
        pass
    
    def decode(self, ids: list[int]) -> str:
        """토큰 ID 리스트 → 텍스트"""
        pass
```

**테스트**: `adapters.get_tokenizer` 구현 후
```bash
uv run pytest tests/test_tokenizer.py
```

---

## 📚 Section 2.7: 토크나이저 실험

### 문제 (tokenizer_experiments) - 4점

**(a)** 압축률 측정:
- TinyStories와 OWT에서 각 10개 문서 샘플링
- 각 토크나이저로 인코딩
- bytes/token 비율 계산

**(b)** 크로스 데이터셋 테스트:
- OWT 샘플을 TinyStories 토크나이저로 인코딩
- 압축률 비교 및 정성적 분석

**(c)** 처리량 추정:
- bytes/second 측정
- Pile 데이터셋(825GB) 토큰화 시간 예측

**(d)** 데이터셋 인코딩 및 저장:
- 학습/검증 데이터셋을 토큰 ID로 변환
- NumPy 배열로 직렬화 (dtype=uint16)
- **질문**: uint16이 적절한 이유?
  - **답**: vocab_size ≤ 65,536이므로 uint16(0-65535)로 충분

---

## 🔑 구현 핵심 요약

### BPE 학습 알고리즘
1. ✅ 256 바이트 어휘로 초기화
2. ✅ 정규식으로 전처리 (특수 토큰 제거 후)
3. ✅ 바이트 쌍 카운팅
4. ✅ 최빈 쌍 병합 (동점은 사전순)
5. ✅ vocab_size 도달까지 반복

### 인코딩
1. ✅ 전처리 토큰화
2. ✅ 각 전처리 토큰에 BPE 병합 적용
3. ✅ 바이트 → vocab ID 변환

### 디코딩
1. ✅ vocab ID → 바이트
2. ✅ UTF-8 디코딩 (errors='replace')

### 최적화 포인트
- ✅ 전처리 병렬화 (multiprocessing)
- ✅ 병합 증분 업데이트
- ✅ 메모리 매핑 (대용량 파일)
- ✅ 지연 평가 (encode_iterable)

### 테스트 통과 필수
```bash
uv run pytest tests/test_train_bpe.py
uv run pytest tests/test_tokenizer.py
```


# BPE 토크나이저 구현 상세 가이드 (Section 2 전체)

## 📚 Section 2.1: Unicode 기초 이해

### Unicode 문자 변환
- `ord()`: 문자 → 코드포인트 (정수)
- `chr()`: 코드포인트 → 문자

```python
>>> ord('牛')  # 29275
>>> chr(29275)  # '牛'
>>> chr(0)  # Null 문자 ('\x00')
```

### 문제 (unicode1) - 1점
**(a)** `chr(0)`이 반환하는 Unicode 문자는?
**(b)** 이 문자의 `__repr__()`과 출력 표현의 차이는?
**(c)** 텍스트에서 이 문자가 나타나면 어떻게 되는지 설명

---

## 📚 Section 2.2: Unicode 인코딩

### UTF-8 인코딩의 핵심

```python
>>> test_string = "hello! こんにちは!"
>>> utf8_encoded = test_string.encode("utf-8")
>>> print(utf8_encoded)
b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'

>>> list(utf8_encoded)  # 바이트 값들 (0-255)
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, ...]

>>> len(test_string)  # 13 (문자 수)
>>> len(utf8_encoded)  # 23 (바이트 수)
```

**핵심**: 
- Unicode 코드포인트 (0-154,997) → UTF-8 바이트 (0-255)
- 256개 바이트 어휘로 모든 텍스트 표현 가능 (OOV 문제 없음)

### 문제 (unicode2) - 3점

**(a)** UTF-8을 UTF-16/UTF-32보다 선호하는 이유는?

**(b)** 다음 함수가 왜 틀렸는지 + 반례 제시:
```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```
**힌트**: 멀티바이트 문자 처리 문제

**(c)** 유효하지 않은 UTF-8 시퀀스 2바이트 예시 + 설명

---

## 📚 Section 2.3: 서브워드 토큰화 개념

### 문제점
- **바이트 레벨**: 시퀀스가 너무 길어짐 (10단어 → 50+ 토큰)
- **단어 레벨**: OOV 문제

### BPE 솔루션
- 256 바이트 어휘 시작
- 자주 나타나는 바이트 쌍을 반복적으로 병합
- 최종 어휘 크기 = 256 + 병합 횟수

---

## 📚 Section 2.4: BPE 학습 알고리즘 (핵심!)

### Step 1: 어휘 초기화
```python
vocab = {i: bytes([i]) for i in range(256)}  # 0-255
# 특수 토큰 추가
vocab[256] = b'<|endoftext|>'
```

### Step 2: 전처리 토큰화 (Pre-tokenization)

**GPT-2 정규식 패턴 사용**:
```python
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

import regex as re
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
```

**중요 규칙**:
1. `re.finditer` 사용 (메모리 효율)
2. **특수 토큰 제거 후** 전처리 실행
3. 특수 토큰 경계에서 분할 (문서 경계 보존)

```python
# 특수 토큰으로 먼저 분할
segments = re.split(r'<\|endoftext\|>', text)
# 각 세그먼트를 개별적으로 전처리
for segment in segments:
    pretokens = re.finditer(PAT, segment)
```

### Step 3: BPE 병합 계산

**알고리즘**:
```python
# 1. 전처리된 토큰과 빈도수
pretokens_freq = {
    (b'l', b'o', b'w'): 5,
    (b'l', b'o', b'w', b'e', b'r'): 2,
    # ...
}

# 2. 바이트 쌍 카운팅
while len(vocab) < vocab_size:
    # 모든 연속된 바이트 쌍의 빈도수 계산
    pair_counts = count_adjacent_pairs(pretokens_freq)
    
    # 3. 가장 빈번한 쌍 선택
    # 동점 시 사전순으로 큰 것 선택
    most_frequent_pair = max(pair_counts.items(), 
                             key=lambda x: (x[1], x[0]))
    
    # 4. 병합 수행
    merge_pair_in_pretokens(most_frequent_pair)
    
    # 5. 어휘에 추가
    vocab[next_id] = most_frequent_pair[0] + most_frequent_pair[1]
    merges.append(most_frequent_pair)
```

**동점 처리 규칙**:
```python
>>> max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])
('BA', 'A')  # 사전순으로 가장 큰 것
```

**중요 최적화**:
- ❌ 나이브: 매 병합마다 전체 순회
- ✅ 최적화: 변경된 쌍만 증분 업데이트

### 병합 예시 (Stylized Example)

**말뭉치**:
```
low low low low low
lower lower widest widest widest  
newest newest newest newest newest newest
```

**전처리 후 빈도**:
```python
{
    (b'l',b'o',b'w'): 5,
    (b'l',b'o',b'w',b'e',b'r'): 2,
    (b'w',b'i',b'd',b'e',b's',b't'): 3,
    (b'n',b'e',b'w',b'e',b's',b't'): 6
}
```

**병합 순서**:
1. `('s','t')` → 빈도 9, `('e','s')`도 9지만 사전순으로 `st` 선택
2. `('e','st')` → 빈도 9
3. `('o','w')` → 빈도 7
4. `('l','ow')` → 빈도 7
5. `('w','est')` → 빈도 9
6. `('n','e')` → 빈도 6

**최종 어휘 (6번 병합)**:
```
[<|endoftext|>, [256개 바이트], st, est, ow, low, west, ne]
```

**토큰화 예시**:
- `newest` → `[ne, west]`

---

## 📚 Section 2.5: BPE 학습 구현 세부사항

### 병렬화 (Parallelization)

**전처리 병렬화**:
```python
# multiprocessing 사용
# 청크는 <|endoftext|> 경계에서만 분할
# 제공된 starter code 사용 가능:
# cs336_basics/pretokenization_example.py
```

**청크 분할 규칙**:
- 특수 토큰 경계에서만 분할
- 문서 경계를 넘는 병합 방지
- 각 프로세스가 독립적으로 처리

### 특수 토큰 처리 순서

```python
# 1. 특수 토큰으로 분할
chunks = re.split("|".join(map(re.escape, special_tokens)), corpus)

# 2. 각 청크 전처리
for chunk in chunks:
    pretokens = re.finditer(PAT, chunk)
    
# 3. BPE 병합 (특수 토큰 경계 넘지 않음)
```

### 문제 (train_bpe) - 15점

**함수 시그니처**:
```python
def train_bpe(input_path: str, 
              vocab_size: int,
              special_tokens: list[str]) -> tuple:
    """
    Returns:
        vocab: dict[int, bytes]  # 토큰 ID → 바이트
        merges: list[tuple[bytes, bytes]]  # 병합 순서
    """
    pass
```

**테스트**: `adapters.run_train_bpe` 구현 후
```bash
uv run pytest tests/test_train_bpe.py
```

---

## 📚 Section 2.5: 실험

### 문제 (train_bpe_tinystories) - 2점

**(a)** TinyStories 학습:
- vocab_size = 10,000
- 특수 토큰: `<|endoftext|>`
- 리소스: ≤30분, ≤30GB RAM
- **힌트**: 멀티프로세싱으로 2분 이내 가능

**질문**:
- 학습 시간과 메모리?
- 가장 긴 토큰? 합리적인가?

**(b)** 프로파일링:
- 가장 시간이 많이 걸리는 부분?

### 문제 (train_bpe_expts_owt) - 2점

**(a)** OpenWebText 학습:
- vocab_size = 32,000
- 리소스: ≤12시간, ≤100GB RAM

**질문**:
- 가장 긴 토큰?

**(b)** TinyStories vs OpenWebText 토크나이저 비교

---

## 📚 Section 2.6: 인코딩/디코딩

### 2.6.1 텍스트 인코딩

**Step 1: 전처리**
```python
text = "the cat ate"
pretokens = ['the', ' cat', ' ate']  # regex로 분할
```

**Step 2: 병합 적용**

```python
# 예: 'the' → [b't', b'h', b'e']
# 학습된 병합 순서대로 적용:
# 1. (b't', b'h') → [b'th', b'e']
# 2. (b'th', b'e') → [b'the']
# 
# 최종: [9] (vocab에서 b'the'의 ID)
```

**전체 예시**:
```python
vocab = {
    0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't',
    6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'
}
merges = [(b't', b'h'), (b' ', b'c'), (b' ', b'a'), 
          (b'th', b'e'), (b' a', b't')]

"the cat ate" → [9, 7, 1, 5, 10, 3]
```

**특수 토큰 처리**:
- 인코딩 전에 특수 토큰 탐지
- 분할 없이 단일 토큰으로 처리

**메모리 효율성**:
- 대용량 파일은 청크 단위 처리
- 토큰이 청크 경계를 넘지 않도록 주의
- `encode_iterable()` 메서드로 지연 평가

### 2.6.2 텍스트 디코딩

```python
def decode(ids: list[int]) -> str:
    # 1. 각 ID를 vocab에서 바이트로 변환
    byte_sequence = b''.join([vocab[id] for id in ids])
    
    # 2. UTF-8로 디코딩
    # errors='replace'로 잘못된 바이트는 U+FFFD로 대체
    return byte_sequence.decode('utf-8', errors='replace')
```

---

## 📚 Section 2.6: Tokenizer 클래스 구현

### 문제 (tokenizer) - 15점

**클래스 인터페이스**:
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
        pass
    
    @classmethod
    def from_files(cls, vocab_filepath: str,
                   merges_filepath: str,
                   special_tokens: list[str] | None = None):
        """직렬화된 vocab/merges 파일에서 로드"""
        pass
    
    def encode(self, text: str) -> list[int]:
        """텍스트 → 토큰 ID 리스트"""
        pass
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        대용량 파일용 지연 평가 인코더
        
        Args:
            iterable: 파일 핸들 등
        Yields:
            토큰 ID
        """
        pass
    
    def decode(self, ids: list[int]) -> str:
        """토큰 ID 리스트 → 텍스트"""
        pass
```

**테스트**: `adapters.get_tokenizer` 구현 후
```bash
uv run pytest tests/test_tokenizer.py
```

---

## 📚 Section 2.7: 토크나이저 실험

### 문제 (tokenizer_experiments) - 4점

**(a)** 압축률 측정:
- TinyStories와 OWT에서 각 10개 문서 샘플링
- 각 토크나이저로 인코딩
- bytes/token 비율 계산

**(b)** 크로스 데이터셋 테스트:
- OWT 샘플을 TinyStories 토크나이저로 인코딩
- 압축률 비교 및 정성적 분석

**(c)** 처리량 추정:
- bytes/second 측정
- Pile 데이터셋(825GB) 토큰화 시간 예측

**(d)** 데이터셋 인코딩 및 저장:
- 학습/검증 데이터셋을 토큰 ID로 변환
- NumPy 배열로 직렬화 (dtype=uint16)
- **질문**: uint16이 적절한 이유?
  - **답**: vocab_size ≤ 65,536이므로 uint16(0-65535)로 충분

---

## 🔑 구현 핵심 요약

### BPE 학습 알고리즘
1. ✅ 256 바이트 어휘로 초기화
2. ✅ 정규식으로 전처리 (특수 토큰 제거 후)
3. ✅ 바이트 쌍 카운팅
4. ✅ 최빈 쌍 병합 (동점은 사전순)
5. ✅ vocab_size 도달까지 반복

### 인코딩
1. ✅ 전처리 토큰화
2. ✅ 각 전처리 토큰에 BPE 병합 적용
3. ✅ 바이트 → vocab ID 변환

### 디코딩
1. ✅ vocab ID → 바이트
2. ✅ UTF-8 디코딩 (errors='replace')

### 최적화 포인트
- ✅ 전처리 병렬화 (multiprocessing)
- ✅ 병합 증분 업데이트
- ✅ 메모리 매핑 (대용량 파일)
- ✅ 지연 평가 (encode_iterable)

### 테스트 통과 필수
```bash
uv run pytest tests/test_train_bpe.py
uv run pytest tests/test_tokenizer.py
```