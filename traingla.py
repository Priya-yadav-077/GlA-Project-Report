import os
import time
import pickle
import torch
import numpy as np
from modelgla import GPTConfig, GPT

# Config & Paths
dataset = 'shakespeare_char'
out_dir = 'out_gla_shakespeare-2'
data_dir = os.path.join('data', dataset)
ckpt_path = os.path.join(out_dir, 'ckpt.pt')
log_path = os.path.join(out_dir, 'metrics.txt')
os.makedirs(out_dir, exist_ok=True)


batch_size = 1 
gradient_accumulation_steps = 1 
max_iters = 5000
eval_interval = 250
eval_iters = 50
learning_rate = 6e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
resume = True 

# Setup
meta_path = os.path.join(data_dir, 'meta.pkl')
with open(meta_path, 'rb') as f:
    meta = pickle.load(f)
vocab_size = meta['vocab_size']

train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - 1024, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+1024]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+1024]).astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

config = GPTConfig(vocab_size=vocab_size)
model = GPT(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# Resume Logic
iter_num = 0
best_val_loss = 1e9
if resume and os.path.exists(ckpt_path):
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']

# Training Loop 
t0 = time.time()
ctx = torch.amp.autocast(device_type='cuda', dtype=getattr(torch, dtype))

while iter_num <= max_iters:
    # Evaluation
    if iter_num % eval_interval == 0:
        model.eval()
        torch.cuda.empty_cache()
        with torch.no_grad():
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch('val')
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            val_loss = losses.mean().item()
            with open(log_path, 'a') as f:
                f.write(f"{iter_num},{val_loss}\n")
            print(f"Step {iter_num}: val loss {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'iter_num': iter_num, 'best_val_loss': best_val_loss}, ckpt_path)
        model.train()
        torch.cuda.empty_cache()

    # Gradient Accumulation Step
    optimizer.zero_grad(set_to_none=True)
    for _ in range(gradient_accumulation_steps):
        X, Y = get_batch('train')
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()

    if iter_num % 5 == 0:
        print(f"iter {iter_num}: loss {loss.item()*gradient_accumulation_steps:.4f}, time {(time.time()-t0)*1000:.2f}ms")
        t0 = time.time()
    iter_num += 1