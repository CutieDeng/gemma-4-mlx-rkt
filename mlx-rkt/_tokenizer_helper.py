import sys, json
from transformers import AutoTokenizer
model_dir = sys.argv[1]
tok = AutoTokenizer.from_pretrained(model_dir)
sys.stdout.write("READY\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line.strip())
    cmd = req["cmd"]
    if cmd == "encode":
        ids = tok.encode(req["text"], add_special_tokens=req.get("add_special", False))
        sys.stdout.write(json.dumps({"ids": ids}) + "\n")
    elif cmd == "decode":
        text = tok.decode(req["ids"], skip_special_tokens=False)
        sys.stdout.write(json.dumps({"text": text}) + "\n")
    elif cmd == "chat":
        messages = req["messages"]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False)
        sys.stdout.write(json.dumps({"text": text, "ids": ids}) + "\n")
    sys.stdout.flush()