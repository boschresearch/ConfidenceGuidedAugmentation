import os
import torch
from tqdm import tqdm

# class-labels for zero-short CLIP prompts
CELEBA_LABELS = ["female face", "male face"]

def celeba_train(epochs, model, teacher, text_features, train_loader, val_loader, criterion, optimizer, device, validation_interval = 1, metrics_log_path=None):
    """
    Trains a student model on the CelebA CelebA-HQ dataset.
    Returns last validation accuracy.
    """
    last_val_acc = 0.0
    for epoch in range(epochs):
        # set epoch for timm sampler
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        
        model.train()
        running_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}"):
            images, labels = images.to(device), labels.to(device)

            # Forward pass of the student model
            outputs = model(images)
            # Forward pass of the teacher model
            with torch.no_grad():
                img_emb_teacher = teacher.encode_image(images)
                img_emb_teacher = img_emb_teacher / img_emb_teacher.norm(dim=-1, keepdim=True)
                logits = 100.0 * img_emb_teacher @ text_features.T
                confs_teacher = torch.softmax(logits, dim=1)
            # loss computations, use teacher confs as labels
            loss = criterion(outputs, confs_teacher)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Compute loss
            running_loss += loss.item()

        epoch_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

        if (epoch + 1) % validation_interval == 0:
            epoch_acc_val, mean_group_acc, worst_group_acc = validate_celeba(model, val_loader, criterion, device)
            # Log metrics to file if path provided
            if metrics_log_path is not None:
                with open(metrics_log_path, "a") as f:
                    f.write(f"{epoch+1},{epoch_acc_val:.6f},{mean_group_acc:.6f},{worst_group_acc:.6f}\n")
            last_val_acc = epoch_acc_val

    return last_val_acc

def validate_celeba(model, val_loader, criterion, device):
    """
    Evaluates the model on a validation dataset of the CelebA-HQ dataset.
    """
    print("Starting validation...")
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # For evaluation on subgroups
    subgroup_correct = {}
    subgroup_total = {}
    for l in [0, 1]:
        for y in [0, 1]:
            for b in [0, 1]:
                subgroup_correct[(l, y, b)] = 0
                subgroup_total[(l, y, b)] = 0

    with torch.no_grad():
        for images, labels, young, brown in tqdm(val_loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device).long().squeeze()
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for i in range(labels.size(0)):
                key = (int(labels[i].item()), int(young[i].item()), int(brown[i].item()))
                subgroup_total[key] += 1
                if predicted[i] == labels[i]:
                    subgroup_correct[key] += 1

    epoch_loss = running_loss / max(1, len(val_loader))
    epoch_acc = correct / max(1, total)
    print(f"Validation Loss: {epoch_loss:.4f}, Validation Accuracy: {epoch_acc:.4f}")
    
    # print subgroup accuracies
    subgroup_accuracies = []
    print("Subgroup Accuracies (label, young, brown):")
    for key in sorted(subgroup_total.keys()):
        total_k = subgroup_total[key]
        correct_k = subgroup_correct[key]
        acc = correct_k / total_k if total_k > 0 else float('nan')
        subgroup_accuracies.append(acc)
        print(f"  {key}: {acc:.4f} ({correct_k}/{total_k})")

    # Compute mean and worst subgroup accuracy (ignore NaN)
    valid_accuracies = [a for a in subgroup_accuracies if not (a != a)]  # filter out NaN
    mean_group_acc = sum(valid_accuracies) / len(valid_accuracies) if valid_accuracies else float('nan')
    worst_group_acc = min(valid_accuracies) if valid_accuracies else float('nan')

    return epoch_acc, mean_group_acc, worst_group_acc
