import os
import torch
from tqdm import tqdm


import torch.distributed as dist
def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0

def imagenet_train(epochs, model, teacher, class_indices, train_loader, val_loader, criterion, optimizer, device, validation_interval = 1, metrics_log_path=None):
    """
    Trains a student model on the ImageNet-100 dataset - must be in a distributed setting.
    Returns last validation accuracy.
    """
    last_val_acc = 0.0
    for epoch in range(epochs):
        # set epoch for DDP sampler
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}" if is_main_process() else None):
            images, labels = images.to(device), labels.to(device)

            # Forward pass of the student model
            outputs = model(images)
            # Forward pass of the teacher model
            with torch.no_grad():
                logits = teacher(images)[:,class_indices]
                confs_teacher = torch.softmax(logits, dim=-1)
            # loss computations, use teacher confs as labels
            loss = criterion(outputs, confs_teacher)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Compute loss
            running_loss += loss.item()

            # --- Start of modification: Compute and accumulate gradient norm ---
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.detach().data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            # running_grad_norm += total_norm
            # --- End of modification ---

        # Reduce loss across all processes
        total_loss = torch.tensor(running_loss, device=device)
        # total_grad_norm = torch.tensor(running_grad_norm, device=device)

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            world_size = dist.get_world_size()
            epoch_loss = total_loss.item() / (max(1, len(train_loader)) * world_size)
            epoch_loss = total_loss.item() / (max(1, len(train_loader)) * world_size)
            # epoch_grad_norm = total_grad_norm.item() / (max(1, len(train_loader)) * world_size)
        else:
            epoch_loss = running_loss / max(1, len(train_loader))
            # epoch_grad_norm = running_grad_norm / max(1, len(train_loader))

        if is_main_process():
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

        if (epoch + 1) % validation_interval == 0:
            # Log metrics to file if path provided, validation only carried out by main process
            if is_main_process() and metrics_log_path is not None:
                epoch_acc_val, mean_group_acc, worst_group_acc = validate_imagenet(model, val_loader, criterion, device)
                with open(metrics_log_path, "a") as f:
                    f.write(f"{epoch+1},{epoch_acc_val:.6f},{mean_group_acc:.6f},{worst_group_acc:.6f}\n")
                last_val_acc = epoch_acc_val

                latest_ckpt_path = os.path.join(os.path.dirname(metrics_log_path), "model_latest.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }, latest_ckpt_path)
                print(f"Saved latest checkpoint to: {latest_ckpt_path}")

    return last_val_acc

def validate_imagenet(model, val_loader, criterion, device):
    """
    Evaluates the model on a validation subset of ImageNet and computes overall accuracy.
    """
    print("Starting validation...")
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # For evaluation on subgroups (classes)
    subgroup_correct = {}
    subgroup_total = {}
    for cls in range(100):
        subgroup_correct[cls] = 0
        subgroup_total[cls] = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader):
            images, labels = images.to(device), labels.to(device).long().squeeze()
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for i in range(labels.size(0)):
                key = int(labels[i].item())
                subgroup_total[key] += 1
                if predicted[i] == labels[i]:
                    subgroup_correct[key] += 1

    # Reduce metrics across all processes
    total_tensor = torch.tensor([running_loss, correct, total], device=device, dtype=torch.float64)
    running_loss, correct, total = total_tensor.tolist()

    epoch_loss = running_loss / max(1, len(val_loader))
    epoch_acc = correct / max(1, total)
    print(f"Validation Loss: {epoch_loss:.4f}, Validation Accuracy: {epoch_acc:.4f}")
    # print subgroup accuracies
    subgroup_accuracies = []
    print("Subgroup Accuracies (label):")
    for key in sorted(subgroup_total.keys()):
        total_k = subgroup_total[key]
        correct_k = subgroup_correct[key]
        acc = correct_k / total_k if total_k > 0 else float('nan')
        subgroup_accuracies.append(acc)
        print(f"  {key}: {acc:.4f} ({correct_k}/{total_k})")

    # Compute mean and worst group accuracy (ignore NaN)
    valid_accuracies = [a for a in subgroup_accuracies if not (a != a)]  # filter out NaN
    mean_group_acc = sum(valid_accuracies) / len(valid_accuracies) if valid_accuracies else float('nan')
    worst_group_acc = min(valid_accuracies) if valid_accuracies else float('nan')

    return epoch_acc, mean_group_acc, worst_group_acc
