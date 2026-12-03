import re
from hashlib import sha256

TOKEN_PATTERN = re.compile(r"\b\w+\b")
TOKENIZER_FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
}
MODEL_CARD = "dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0"


def words(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def verify_tokenizer_file(name: str, data: bytes) -> None:
    if sha256(data).hexdigest() != TOKENIZER_FILES[name]:
        raise ValueError(f"Tokenizer asset does not match its pinned hash: {name}.")
