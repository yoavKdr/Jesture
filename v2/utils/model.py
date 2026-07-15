# model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

# math
import numpy as np

# system
import sys
import os
import shutil
from datetime import datetime


# files
import csv
import yaml

# my
from config import Config


class MLP(nn.Module):
    def __init__(self, lr=0.001, dropout=0.3):
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_path_exists = os.path.exists(Config.MODEL_PATH)
        model_file_exists = os.path.exists(Config.MODEL_FILE_PATH)
        dictionary_file_exists = os.path.exists(Config.DICTIONARY_FILE_PATH)

        if (not model_path_exists) or (model_path_exists and (not dictionary_file_exists)):
            self.new_model_folder()
        
        self.default = not model_file_exists

        can_train = False
        if not model_file_exists:
            print("When collecting data for a new model make sure to update the labels")
            print(f"Go to {Config.DICTIONARY_FILE_PATH} to change labels")
            print("And then relanch the program")

            print("To train a new model you need minimum 800 line in the data set")
            print("If you want to change the labels for a existing model, you must delet the .pt file")

            if os.path.exists(Config.DATA_FOLDER_PATH) and len(os.listdir(Config.DATA_FOLDER_PATH)) > 0:
                print("The given model hasent been train")
                self.load_labels()
                self.default = False
                can_train = True
            else:
                self.load_labels(Config.DEFAULT_DICTIONARY_FILE_PATH)

                with open(Config.DICTIONARY_FILE_PATH, "r") as f:
                    self.label_map2 = yaml.safe_load(f)
                self.classes2 = list(self.label_map2.keys())
        else:
            self.load_labels()

        self.model = nn.Sequential(
            nn.Linear(42, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, len(self.classes))
        )

        self.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        if can_train:
            self.train_model()

        self.load_model()

    def forward(self, x):
        return self.model(x)
    
    # ----- Model Functions -----
    def train_model(self, epochs=50, batch_size=64, validation_split=0.2, early_stop_patience=7):
        if not Config.TRAINABLE:
            print("The model is untrainable")
            return
        if self.default:
            print("Cant train the default model.")
            print(f"Make sure you have data at {Config.DATA_FOLDER_PATH} and reset the program.")
            return

        print("Training started")

        X, y = self.load_data()
        dataset = TensorDataset(X, y)

        # -------- Validation Split --------
        val_size = int(len(dataset) * validation_split)
        train_size = len(dataset) - val_size

        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size = batch_size)

        best_val_loss = float("inf")
        patience_counter = 0

        print(f"Training on {self.device}")

        for epoch in range(epochs):

            # -------- Training --------
            self.train()
            train_loss = 0
            correct = 0
            total = 0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                outputs = self(batch_x)
                loss = self.criterion(outputs, batch_y)

                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)

            train_acc = correct / total

            # -------- Validation --------
            self.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs = self(batch_x)
                    loss = self.criterion(outputs, batch_y)

                    val_loss += loss.item()

                    preds = torch.argmax(outputs, dim=1)
                    val_correct += (preds == batch_y).sum().item()
                    val_total += batch_y.size(0)

            val_acc = val_correct / val_total

            status = [
                f"| Epoch {epoch+1}/{epochs}",
                f"| Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}",
                f"| Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}",
            ]
            if epoch > 0:
                print(f"\033[{len(status)}A", end="")
                # sys.stdout.write(f"\033[{len(status)}F")

            print("\n".join(status))


            # -------- Early Stopping --------
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                self.save_model()
                # print("Model improved → Saved")
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                print("Early stopping triggered.")
                break
        
        print("Training finished.")

    def predict(self, points):
        points = np.array(points, dtype=np.float32)
        points = (points - points.mean()) / (points.std() + 1e-8)

        x = torch.tensor(points, dtype=torch.float32).unsqueeze(0).to(self.device)

        self.eval()
        with torch.no_grad():
            output = self(x)
            prediction = torch.argmax(output, dim=1)

        index = prediction.item()

        return index
    
    def predict_label(self, points):
        return self.index_to_label(self.predict(points))

    def predict_meaning(self, points):
        return self.label_to_meaning(self.predict_label(points))

    def new_model_folder(self):
        print("Creating new model folder")
        os.makedirs(os.path.dirname(Config.DICTIONARY_FILE_PATH), exist_ok=True)
        shutil.copy2(Config.DEFAULT_DICTIONARY_FILE_PATH, Config.DICTIONARY_FILE_PATH)

    # ----- Model File Functions -----
    def save_model(self, path = Config.MODEL_FILE_PATH):
        torch.save(self.state_dict(), path)

    def load_model(self, path = Config.MODEL_FILE_PATH):
        if not os.path.exists(path):
            print("Model not found")
            path = Config.DEFAULT_MODEL_FILE_PATH
            print("Loading default model")

        self.load_state_dict(torch.load(path, map_location = self.device))
        self.eval()
        print("Model loaded.")
    
    # ----- Labels File Functions -----
    def load_labels(self, path = Config.DICTIONARY_FILE_PATH):
        if not os.path.exists(path):
            path = Config.DEFAULT_DICTIONARY_FILE_PATH

        with open(path, "r") as f:
            self.label_map = yaml.safe_load(f)
        self.classes = list(self.label_map.keys())

    def label_to_index(self, label):
        try:
            return self.classes.index(label)
        except ValueError:
            raise ValueError("Provided label is not in the label dictionary")
    
    def label_to_meaning(self, label):
        if label in self.label_map:
            return self.label_map[label]
        else:
            raise ValueError(f"Label '{label}' not found in label_map")
    
    def index_to_label(self, index):
        if 0 <= index < len(self.classes):
            return self.classes[index]
        else:
            raise ValueError("Provided index is out of range")

    @classmethod
    def valid_label(cls, key):
        return (ord('a') <= key <= ord('z') or
        ord('A') <= key <= ord('Z') or
        ord('0') <= key <= ord('9'))
    
    # ----- Data Files Functions -----
    def load_data(self, path = Config.DATA_FOLDER_PATH):
        if os.path.exists(path) == False:
            path = Config.DEFAULT_DATA_FOLDER_PATH

        print("Loading data")

        features_list = []
        labels_list = []

        if os.path.isfile(path):
            if os.path.splitext(path)[1].lower() == ".csv":
                files = [path]
            else:
                raise ValueError("Provided file isnt .csv")
        elif os.path.isdir(path):
            files = [
                os.path.join(path, f)
                for f in os.listdir(path)
                if f.endswith(".csv")
            ]
        else:
            raise ValueError("Provided path is not a file or directory")

        for file_path in files:
            with open(file_path, "r") as f:
                reader = csv.reader(f)

                for row in reader:
                    if len(row) == 0:
                        continue

                    labels_list.append(int(self.label_to_index(row[0])))
                    features_list.append(list(map(float, row[1:])))

        X = torch.tensor(features_list, dtype=torch.float32)
        y = torch.tensor(labels_list, dtype=torch.long)

        #X = (X - X.mean(dim=0)) / (X.std(dim=0) + 1e-8)
        X_mean = X.mean(dim=0)
        X_std = X.std(dim=0)
        X_std[X_std < 1e-8] = 1.0
        X = (X - X_mean) / X_std

        print("Data loaded successfully")
        return X, y
    
    def save_data(self, key, points, path = Config.DATA_FOLDER_PATH):
        if not Config.TRAINABLE:
            print("The model is untrainable")
            return
        if self.default:   
            if chr(key) not in self.classes2:
                print("The given label isnt in the dictionary.")
                print(f"Go to {Config.DICTIONARY_FILE_PATH} to add label.")
                print(f"The Given key is: {chr(key)}")
                print(f"Expecting to: {self.classes2}")
                return
        elif chr(key) not in self.classes:
            print("The given label isnt in the dictionary.")
            print(f"Go to {Config.DICTIONARY_FILE_PATH} to add label.")
            print(f"the Given key is: {chr(key)}")
            print(f"Expecting to: {self.classes}")
            return

        csv_file = os.path.join(path, f"{datetime.now().strftime('%Y-%m-%d_%H')}.csv")
        os.makedirs(os.path.dirname(csv_file), exist_ok=True)

        print(f"Saving the data at {csv_file}")

        with open(csv_file, mode="a", newline="") as file:
            file.write(f"{chr(key)}," + ",".join(map(str, points)) +"\n")
    # Others