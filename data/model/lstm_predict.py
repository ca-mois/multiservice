import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import matplotlib.pyplot as plt
import numpy as np

block_size = 5
traffic_factor = 1
service_id = "f9ed61a0d87e9801"
name_suffix = f"{block_size}m_{traffic_factor}_traffic_{service_id}"

class TimeSeriesDataset(Dataset):
    def __init__(self, data, sequence_length):
        self.data = data
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.data) - self.sequence_length

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.sequence_length]
        y = self.data[idx+self.sequence_length]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_layers=4, dropout=0.5):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            dropout=dropout, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out


# ==== 3. Tiền xử lý dữ liệu ====
df = pd.read_csv(f'../invocation_profile_{service_id}.csv')
flattened_array = df.iloc[:, 4:].to_numpy().ravel().reshape(-1, 1)
flattened_array = flattened_array * traffic_factor

n = len(flattened_array) // block_size * block_size   
arr_trimmed = flattened_array[:n]                     
avg_blocks = arr_trimmed.reshape(-1, block_size).mean(axis=1)


scaler = MinMaxScaler()
arr_trimmed = scaler.fit_transform(arr_trimmed)
joblib.dump(scaler, f'scaler_{name_suffix}.save')

train_ratio = 0.50
train_size = int(len(arr_trimmed) * train_ratio)

train_data = arr_trimmed[:train_size]
test_data = arr_trimmed[train_size:]

sequence_length = 12
batch_size = 32

train_dataset = TimeSeriesDataset(train_data, sequence_length)
test_dataset = TimeSeriesDataset(test_data, sequence_length)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = LSTMModel(input_size=1).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 500
best_loss = float('inf')

losses = []

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        output = model(x_batch)
        loss = criterion(output.squeeze(), y_batch.squeeze())
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

    # save best model
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), f'lstm_model_{name_suffix}.pt')

plt.plot(losses, label='train')
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig('loss_plot.png')
plt.close()

model.load_state_dict(torch.load(f'lstm_model_{name_suffix}.pt'))
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch = x_batch.to(device)
        preds = model(x_batch)
        y_pred.extend(preds.cpu().numpy().squeeze())
        y_true.extend(y_batch.numpy().squeeze())

y_true = np.array(y_true).reshape(-1, 1)
y_pred = np.array(y_pred).reshape(-1, 1)

y_true_rescaled = scaler.inverse_transform(y_true)
y_pred_rescaled = scaler.inverse_transform(y_pred)
x_axis = np.arange(len(y_true_rescaled)) * block_size

np.save(f'lstm_predictions_{name_suffix}.npy', y_pred_rescaled)

plt.figure(figsize=(14, 5))
plt.plot(x_axis, y_true_rescaled, label='Actual', linewidth=2)
plt.plot(x_axis, y_pred_rescaled, label='Predicted', linestyle='--')
plt.title("Time Series Prediction on Test Set")
plt.xlabel("Time Step")
plt.ylabel("Number of Requests")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('prediction_plot.png')
plt.close()

final_test_loss = np.mean((y_pred_rescaled - y_true_rescaled) ** 2)
print(f'Test Loss (MSE): {final_test_loss:.4f}')