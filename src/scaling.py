import os
import shutil
import torch
import torch.optim as optim
from torch.utils.data import Subset 
from UDD import UDD
from data_loader import Multi_view_data
import warnings
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
import pandas as pd
import argparse

class AverageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def test(model, test_loader, epoch, output_file, mask):
    model.eval()
    loss_meter = AverageMeter()
    correct_num, data_num = 0, 0
    uncertainty = 0
    y_true, y_pred, y_score = [], [], []
    patient_results = []
    for batch_idx, (data, target) in enumerate(test_loader):
        for v_num in range(len(data)):
            data[v_num] = data[v_num].cuda()
        data_num += target.size(0)

        with torch.no_grad():
            
            target = target.long().cuda()
            evidences, evidence_a, loss, u_a = model(data, target, epoch, mask=mask)
            uncertainty += u_a.sum().item()
            _, predicted = torch.max(evidence_a.data, 1)
            correct_num += (predicted == target).sum().item()
            loss_meter.update(loss.item())

            y_true.extend(target.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

            # Save positive class scores when calculating AUC for binary classification
            if num_class == 2:
                prob = torch.softmax(evidence_a, dim=1)[:, 1]
                y_score.extend(prob.cpu().numpy())

            batch_size = target.size(0)
            for i in range(batch_size):
                patient_results.append({
                    'patient_id': len(patient_results),
                    'u': u_a[i].item(),
                    'label': target[i].item(),
                    'pred': predicted[i].item()
                })

    avg_uncertainty = uncertainty / data_num

    with open(output_file, 'w') as f:
        f.write('patient_id,u,label,pred\n')
        for result in patient_results:
            f.write(f"{result['patient_id']},{result['u']:.4f},{result['label']},{result['pred']}\n")

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='binary' if num_class == 2 else 'weighted')

    if num_class == 2:
        auc = roc_auc_score(y_true, y_score)
        return loss_meter.avg, acc, f1, auc, avg_uncertainty
    else:
        micro_f1 = f1_score(y_true, y_pred, average='micro')
        return loss_meter.avg, acc, f1, micro_f1, avg_uncertainty

# Modify get_save_path to support Scaling identifier
def get_save_path(args, mask_name=None, ratio=1.0):
    param_str = (
        f"{mask_name}_"
        f"model{args.model}_{args.lr}_dim{args.dims}_"
        f"dp{args.depth}_head{args.heads}_"
        f"dim_head{args.dims // args.heads}_"
        f"seq_len{args.seq_len}_"
        f"patch_Size{args.patch_size}_lambda-epochs{args.lambda_epochs}_"
        f"attention_dropout{args.attention_dropout}_dropout_rate{args.dropout_rate}_bs{args.batch_size}_ratio{ratio}"
    )
    # Store in a dedicated Scaling folder
    path = os.path.join(args.save_path, "Scaling_Test", args.data_folder, param_str)
    return path

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument("--data_path", type=str, default="/media/yehong/873dff53-8988-44a7-b3f3-fa9f8183b4c0/Gen_Classification/data")
    parser.add_argument("--data_folder", type=str, default="LGG")
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lambda_epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument("--view_list", type=str, default="1,2,3")
    parser.add_argument("--save_path", type=str, default="/media/yehong/873dff53-8988-44a7-b3f3-fa9f8183b4c0/Gen_Classification/Scaling_result")
    parser.add_argument('--test_interval', type=int, default=5)
    
    parser.add_argument('--attention_dropout', type=float, default=0.4)
    parser.add_argument('--dropout_rate', type=float, default=0.3)
    parser.add_argument('--model', type=str, default='Concated')
    parser.add_argument('--dims',  type=int, default=256)
    parser.add_argument('--depth',  type=int, default=4)
    parser.add_argument('--heads',  type=int, default=8)
    parser.add_argument('--seq_len',  type=int, default=2000)
    parser.add_argument('--patch_size',  type=int, default=25)
    args = parser.parse_args()

    # 1. Define data scaling ratios
    scaling_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # 2. Best parameter configuration table (please ensure to fill in the best architecture parameters you found previously)
    
    dataset_configs = {
        'LGG': {
            'num_class': 2, 'seq_len': 2000,
            'V1':  {'lr': 0.00001,  'ps': 100, 'dims': 128, 'heads': 32, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V2':  {'lr': 0.00005,  'ps': 25, 'dims': 256, 'heads':8, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V3':  {'lr': 0.001, 'ps': 200, 'dims': 128, 'heads':16, 'depth': 5, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V12': {'lr': 0.00005,  'ps': 50, 'dims': 768, 'heads':8, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 32, 'attention_dropout': 0.5},
            'V13': {'lr': 0.00001,  'ps': 50, 'dims': 1024, 'heads':8, 'depth': 2, 'dropout_rate': 0.1, 'batch_size': 256, 'attention_dropout': 0.2},
            'V23': {'lr': 0.00001, 'ps': 200, 'dims': 1024, 'heads':8, 'depth': 3, 'dropout_rate': 0.2, 'batch_size': 128, 'attention_dropout': 0.4},
            'All': {'lr': 0.00001, 'ps': 50, 'dims': 256, 'heads':32, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4}
        },
        'ROSMAP': {
            'num_class': 2, 'seq_len': 200,
            'V1':  {'lr': 0.00005,  'ps': 50, 'dims': 512, 'heads':8, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V2':  {'lr': 0.00005,  'ps': 25, 'dims': 256, 'heads':8, 'depth': 2, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V3':  {'lr': 0.0001, 'ps': 100, 'dims': 512, 'heads':32, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V12': {'lr': 0.001,  'ps': 100, 'dims': 256, 'heads':32, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V13': {'lr': 0.001 ,  'ps': 200, 'dims': 256, 'heads':32, 'depth': 6, 'dropout_rate': 0.2, 'batch_size': 256, 'attention_dropout': 0.4},
            'V23': {'lr': 0.00001, 'ps': 100, 'dims': 256, 'heads':2, 'depth': 3, 'dropout_rate': 0.2, 'batch_size': 32, 'attention_dropout': 0.5},
            'All': {'lr': 0.001, 'ps': 25, 'dims': 128, 'heads': 16, 'depth': 3, 'dropout_rate': 0.1, 'batch_size': 128, 'attention_dropout': 0.4}
        },
        'BRCA': {
            'num_class': 5, 'seq_len': 1000,
            'V1':  {'lr': 0.001,    'ps': 50, 'dims': 256, 'heads':8, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V2':  {'lr': 0.001,    'ps': 100, 'dims': 128, 'heads':4, 'depth': 2, 'dropout_rate': 0.4, 'batch_size': 32, 'attention_dropout': 0.1},
            'V3':  {'lr': 0.0001,   'ps': 25, 'dims': 512, 'heads':8, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4},
            'V12': {'lr': 0.0001,   'ps': 200, 'dims': 1024, 'heads':2, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 64, 'attention_dropout': 0.1},
            'V13': {'lr': 0.0001 ,  'ps': 100, 'dims': 256, 'heads':8, 'depth': 6, 'dropout_rate': 0.2, 'batch_size': 128, 'attention_dropout': 0.4},
            'V23': {'lr': 0.001,    'ps': 100, 'dims': 256, 'heads':32, 'depth': 3, 'dropout_rate': 0.4, 'batch_size': 128, 'attention_dropout': 0.4},
            'All': {'lr': 0.00005,  'ps': 200, 'dims': 1024, 'heads':2, 'depth': 4, 'dropout_rate': 0.3, 'batch_size': 128, 'attention_dropout': 0.4}
        },
        'KIPAN': {
            'num_class': 3, 'seq_len': 2000,
            'V1':  {'lr': 0.0001,  'ps': 100, 'dims': 256, 'heads':8, 'depth': 4, 'dropout_rate': 0.5, 'batch_size': 16, 'attention_dropout': 0.4},
            'V2':  {'lr': 0.0001,  'ps': 100, 'dims': 256, 'heads':8, 'depth': 5, 'dropout_rate': 0.1, 'batch_size': 128, 'attention_dropout': 0.4},
            'V3':  {'lr': 0.0001,  'ps': 50, 'dims': 256, 'heads':8, 'depth': 6, 'dropout_rate': 0.5, 'batch_size': 64, 'attention_dropout': 0.1},
            'V12': {'lr': 0.0001,  'ps': 100, 'dims': 128, 'heads':4, 'depth': 3, 'dropout_rate': 0.4, 'batch_size': 16, 'attention_dropout': 0.5},
            'V13': {'lr': 0.00005,  'ps': 100, 'dims': 768, 'heads':16, 'depth': 5, 'dropout_rate': 0.4, 'batch_size': 32, 'attention_dropout': 0.2},
            'V23': {'lr': 0.0001, 'ps': 100, 'dims': 128, 'heads':4, 'depth': 6, 'dropout_rate': 0.4, 'batch_size': 32, 'attention_dropout': 0.2},
            'All': {'lr': 0.0001, 'ps': 200, 'dims': 256, 'heads':32, 'depth': 2, 'dropout_rate': 0.2, 'batch_size': 64, 'attention_dropout': 0.5}
        }
    }
        


    for ds_name, ds_info in dataset_configs.items():
        args.data_folder = ds_name
        args.seq_len = ds_info['seq_len']
        num_class = ds_info['num_class']
    
        all_masks = {'V1':[True, False, False], 'V2':[False, True, False], 'V3':[False, False, True],
                    'V12':[True, True, False], 'V13':[True, False, True], 'V23':[False, True, True], 'All':[True, True, True]}

        for mask_name, mask in all_masks.items():
            if mask_name not in ds_info: continue
            
            # Lock the best architecture parameters for this Mask
            best_cfg = ds_info[mask_name]
            args.lr, args.patch_size = best_cfg['lr'], best_cfg['ps']
            args.dims, args.heads = best_cfg['dims'], best_cfg['heads']
            args.depth, args.dropout_rate, = best_cfg['depth'], best_cfg['dropout_rate']
            args.attention_dropout = best_cfg['attention_dropout']
            args.batch_size = best_cfg['batch_size']

            for ratio in scaling_ratios:
                save_path = get_save_path(args, mask_name=mask_name, ratio=ratio)
                history_full_path = os.path.join(save_path, f"training_history_{mask_name}.csv")

                if os.path.exists(history_full_path):
                    print(f"Skip completed: {ds_name}-{mask_name} Ratio:{ratio}")
                    continue

                print(f"\n" + "-"*30 + f"\nRunning Scaling: {ds_name} | {mask_name} | Ratio: {ratio}\n" + "-"*30)
                os.makedirs(save_path, exist_ok=True)

                # --- Data Loading and Subset Extraction ---
                full_data_path = os.path.join(args.data_path, args.data_folder)
                full_train_dataset = Multi_view_data(full_data_path, args.view_list.split(","), target_len=args.seq_len, train=True)
                
                # Calculate subset size and random indices
                g_seed = torch.Generator()
                g_seed.manual_seed(42)
                subset_size = int(ratio * len(full_train_dataset))
                indices = torch.randperm(len(full_train_dataset), generator=g_seed)[:subset_size]
                train_subset = Subset(full_train_dataset, indices)
                
                train_loader = torch.utils.data.DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
                test_loader = torch.utils.data.DataLoader(
                    Multi_view_data(full_data_path, args.view_list.split(","), target_len=args.seq_len, train=False),
                    batch_size=args.batch_size, shuffle=False)

                # --- Initialize model and training (this part of the logic is consistent with your original code) ---
                model = UDD(classes=num_class, dim=args.dims, depth=args.depth, heads=args.heads, 
                            seq_len=args.seq_len, patch_size=args.patch_size,
                            lambda_epochs=args.lambda_epochs, dropout_rate=args.dropout_rate,
                            attention_dropout=args.attention_dropout).cuda()

                optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
                
                best_acc = 0.0
                best_epoch = 0
                results_history = [] 

                for epoch in range(1, args.epochs + 1):
                    
                    #training
                    model.train()
                    loss_meter = AverageMeter()
                    for batch_idx, (data, target) in enumerate(train_loader):
                        for v_num in range(len(data)):
                            data[v_num] = data[v_num].cuda()
                        target = target.long().cuda()
                        optimizer.zero_grad()
                        
                        evidences, evidence_a, loss, u_a = model(data, target, epoch, mask=mask)
                        loss.backward()
                        optimizer.step()
                        loss_meter.update(loss.item())


                    if epoch % args.test_interval == 0 or epoch == args.epochs:            
                        # Execute test and get return parameters
                        # Note: According to your test function definition, multi-class returns micro_f1, binary classification returns auc
                        result_df_path = f"{save_path}/result_{mask_name}.csv"
                        res = test(model, test_loader, epoch, result_df_path, mask)
                        t_loss, t_acc, t_f1, t_metric, t_u = res
                        record = {
                            'epoch': epoch,
                            'loss': round(t_loss, 3),
                            'acc': round(t_acc, 3),
                            'f1': round(t_f1, 3),
                            'metric': round(t_metric, 3), # AUC for binary classification, Micro-F1 for multi-class
                            'uncertainty': round(t_u, 3)
                        }
                        # Record the results to the list
                        results_history.append(record)

                        # 3. Check and save the best model
                        if t_acc > best_acc:
                            best_acc = t_acc
                            best_epoch = epoch
                            # Create model save path
                            torch.save(model.state_dict(), f"{save_path}/best_model.pth")
                            current_csv = f"{save_path}/result_{mask_name}.csv"
                            best_csv = f"{save_path}/best_result_{mask_name}.csv"
                            
                            if os.path.exists(current_csv):
                                shutil.copy(current_csv, best_csv) # Copy file

                            print(f"[{mask_name}] Epoch {epoch}: Best Acc obtained: {best_acc:.4f}")

                # 4. After training, save all historical records to CSV
                history_df = pd.DataFrame(results_history)
                history_df.to_csv(f"{save_path}/training_history_{mask_name}.csv", index=False)
                print(f"Combination {mask_name} completed. Best Acc: {best_acc:.4f} (Epoch {best_epoch})")

                del model, optimizer
                torch.cuda.empty_cache()