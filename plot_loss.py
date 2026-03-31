import re 
import matplotlib.pyplot as plt

log_file= "logs/nanogpt-train-449798.out"

iters=[]
val_losses=[]

pattern = re.compile(r"iter (\d+):.*best_val_loss ([0-9]+)")

with open(log_file, "r") as f:
	for line in f:
		match= pattern.search(line)
		if match:
			iters.append(int(match.group(1)))
			val_losses.append(float(match.group(2)))
plt.plot(iters, val_losses)
plt.xlabel("Iteration")
plt.ylabel("Validation Loss")
plt.title("Validation Loss Curve")
plt.grid(True)
plt.savefig("val_loss.png")
print("Saved plot to val_loss.png")
