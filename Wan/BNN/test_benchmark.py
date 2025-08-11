import argparse
import os
import torch
import torch.nn as nn
import torch.nn.parallel
# from models.VGG_models import * # Assuming vgg_bnn might be here or in vgg.py
# from models.resnet_models import *
from models.vgg import * # Make sure vgg_bnn is correctly imported from your vgg.py
import data_loaders
from functions import seed_all # Assuming seed_all is in functions.py

# It's good practice to define device selection early and consistently.
# However, for a test script that might run on different environments,
# it might be better to not hardcode CUDA_VISIBLE_DEVICES here
# or make it configurable if necessary.
# os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3,4" # Keep if you always test on these specific GPUs
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

def evaluate_model(model_path, test_loader, num_classes, batch_size_eval):
    """
    Loads a trained model and evaluates its accuracy on the test set.

    Args:
        model_path (str): Path to the saved model checkpoint (.pth file).
        test_loader (torch.utils.data.DataLoader): DataLoader for the test set.
        num_classes (int): Number of classes in the dataset.
        batch_size_eval (int): Batch size used for evaluation (can be different from training).
    """
    print(f"Loading model from: {model_path}")
    print(f"Using device: {device}")
    print(f"Evaluation batch size: {batch_size_eval}")

    # Initialize the model structure
    # IMPORTANT: Ensure vgg_bnn is the same architecture used for training the checkpoint
    model = vgg0(num_classes=num_classes)

    # Load the saved state dictionary
    # If the model was saved using DataParallel, the keys will have a 'module.' prefix.
    # We need to handle this, or save the model.module.state_dict() during training.
    # The provided training script saves `parallel_model.module.state_dict()`, so no prefix issues.
    try:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model checkpoint not found at {model_path}")
        return
    except Exception as e:
        print(f"Error loading model state_dict: {e}")
        print("This might happen if the model architecture in the test script ")
        print("does not match the one used for training the checkpoint, ")
        print("or if the checkpoint is corrupted.")
        return

    # If you have multiple GPUs and want to use DataParallel for testing (usually not necessary for speed unless batch_size is huge)
    # if torch.cuda.device_count() > 1 and device.type == 'cuda':
    #     print(f"Using {torch.cuda.device_count()} GPUs for evaluation!")
    #     model = nn.DataParallel(model)
    model.to(device)
    model.eval() # Set the model to evaluation mode

    correct = 0
    total = 0
    # No need for criterion or optimizer during testing, unless you are doing specific types of analysis
    # criterion = nn.CrossEntropyLoss().to(device)
    # total_loss = 0

    with torch.no_grad(): # Disable gradient calculations for efficiency
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            # loss = criterion(outputs, targets) # Optional: if you want to calculate test loss
            # total_loss += loss.item()

            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if (batch_idx + 1) % 50 == 0: # Print progress every 50 batches
                current_acc = 100. * correct / total
                print(f"Batch {batch_idx + 1}/{len(test_loader)}\tCurrent Accuracy: {current_acc:.3f}%")

    final_acc = 100. * correct / total
    # avg_loss = total_loss / len(test_loader) # Optional

    print("\n--- Test Results ---")
    print(f"Model: {model_path}")
    print(f"Total samples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {final_acc:.3f}%")
    # print(f"Average Loss: {avg_loss:.4f}") # Optional

    # Here you can add code for more detailed analysis, e.g., per-class accuracy, confusion matrix
    # Or save results to a file
    # with open("test_accuracy_results.txt", "a") as f:
    #     f.write(f"Model: {model_path}, Accuracy: {final_acc:.3f}%\n")

    return final_acc

if __name__ == '__main__':
    # --- Argument Parsing for Test Script ---
    # It's good to have some arguments configurable for the test script as well.
    parser_test = argparse.ArgumentParser(description='PyTorch Model Evaluation Script')
    parser_test.add_argument('--ckpt',
                             type=str,
                             default=None,
                             # default="/home/zhaory/Wan/BNN/ckpt/vggtest.pth", # Default from your request
                             help='Path to the model checkpoint (.pth file)')
    parser_test.add_argument('--ckpt_dir',
                             type=str,
                             default="ckpt", # Default checkpoint directory
                             help='Directory where checkpoints are stored')
    parser_test.add_argument('--data_workers',
                             default=4, # Can be fewer than training
                             type=int,
                             help='Number of data loading workers')
    parser_test.add_argument('--batch_size_eval',
                             default=256, # Can be larger than training if GPU memory allows
                             type=int,
                             help='Batch size for evaluation')
    parser_test.add_argument('--num_classes',
                             default=10, # For CIFAR-10
                             type=int,
                             help='Number of classes in the dataset')
    parser_test.add_argument('--seed',
                             default=42, # Different seed for test is fine, or same as training
                             type=int,
                             help='Seed for reproducibility (mainly for data loading if shuffle was True, though usually False for test)')
    args_test = parser_test.parse_args()

    # Set seed
    if args_test.seed is not None:
        seed_all(args_test.seed) # Assuming seed_all handles torch, numpy, random seeds

    # --- Prepare DataLoader ---
    # Assuming 'data_loaders.build_cifar()' returns (train_dataset, val_dataset)
    # We only need the validation/test dataset here.
    try:
        _, test_dataset = data_loaders.build_cifar()
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure 'data_loaders.py' and its dependencies are correctly set up.")
        exit()

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args_test.batch_size_eval,
        shuffle=False, # Shuffle is typically False for test/evaluation
        num_workers=args_test.data_workers,
        pin_memory=True # Good practice if using GPU
    )

    print("Test data loaded successfully.")
    print(f"Number of test samples: {len(test_dataset)}")
    print(f"Number of test batches: {len(test_loader)}")


    # --- Run Evaluation ---
    evaluate_model(
        model_path=os.path.join(args_test.ckpt_dir, args_test.ckpt + '.pth'),
        test_loader=test_loader,
        num_classes=args_test.num_classes,
        batch_size_eval=args_test.batch_size_eval
    )

    print("\nEvaluation finished.")