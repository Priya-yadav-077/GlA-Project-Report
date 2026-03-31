import os
import time
import pickle
import torch
import numpy as np
from modellin import GPTConfig, GPT

# Paths
dataset = 'shakespeare_char'
out_dir = 'out-lin-shakespeare-2'
ckpt_path = os.path.join(out_dir, 'ckpt.pt')
log_path = os.path.join(out_dir, 'metrics.txt')
os.makedirs(out_dir, exist_ok=True)

# Hyperparams
batch_size = 1 
gradient_accumulation_steps = 32 
max_iters = 5000
eval_interval = 250
eval_iters = 50
learning_rate = 1e-3
grad_clip = 1.0 # From train.py
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'


data_dir = os.path.join('data', dataset)
train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - 256, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+256]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+256]).astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

# Init
with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as f:
    vocab_size = pickle.load(f)['vocab_size']

config = GPTConfig(vocab_size=vocab_size, n_layer=6, n_head=6, n_embd=384, block_size=256)
model = GPT(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

iter_num = 0
best_val_loss = 1e9
ctx = torch.amp.autocast(device_type='cuda', dtype=getattr(torch, dtype))

print(f"Starting Linformer Training...")

while iter_num <= max_iters:
    if iter_num % eval_interval == 0:
        model.eval()
        with torch.no_grad():
            losses = [model(X, Y)[1].item() for X, Y in [get_batch('val') for _ in range(eval_iters)]]
            val_loss = np.mean(losses)
            print(f"Step {iter_num}: val loss {val_loss:.4f}")
            with open(log_path, 'a') as f: f.write(f"{iter_num},{val_loss}\n")
            
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': config,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                }
                torch.save(checkpoint, ckpt_path)
                print(f"Saved new best model to {ckpt_path}")
        model.train()

    optimizer.zero_grad(set_to_none=True)
    for _ in range(gradient_accumulation_steps):
        X, Y = get_batch('train')
        with ctx:
            _, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps
        scaler.scale(loss).backward()

   
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    scaler.step(optimizer)
    scaler.update()
    
    if iter_num % 10 == 0:
        print(f"iter {iter_num}: loss {loss.item()*32:.4f}")
    iter_num += 1