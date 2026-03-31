# training a miniature Linformer model on shakespeare
# staying consistent with GLA and baby GPT for fair comparison

out_dir = 'out-lin-shakespeare-char-2' 
eval_interval = 250
eval_iters = 200
log_interval = 10

# save when val improves
always_save_checkpoint = False

wandb_log = False
dataset = 'shakespeare_char'


gradient_accumulation_steps = 32
batch_size = 1 
block_size = 256 


n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2


linformer_k = 128 

learning_rate = 1e-3 
max_iters = 5000
lr_decay_iters = 5000 
min_lr = 1e-4 
beta2 = 0.99 

warmup_iters = 100 


compile = False