
class IrishDataset(Dataset): # Not binning data; already binned by hours; expect no NaNs

    def __init__(self, df, feature_cols, target_cols, seq = 12):
        self.seq_len = seq

        self.x_y = df[feature_cols].values.astype(np.float32) # data sample rows containing both target and input
        self.x = df[feature_cols].values.astype(np.float32) # x values extracted from pd df; numpy ndarray object
        self.y = df[target_cols].values.astype(np.float32) # y values extracted from pd df; temp is y val
        self.valid_idxs = [
             i for i in range(len(self.x_y)-self.seq_len) 
            ] # number of sequences

        # Normalize per FEATURE -> avoids normalizing out of scope/context; same val cols will not effect cols with differing vals (no std=0 -> NaN whole table)
        self.x_mean = self.x.mean(axis=0) # returns an array of the means;
        self.x_std = self.x.std(axis=0) # calc std per feature col -> axis=0 specifies through cols

        std_0 = self.x_std == 0
        # account for when cols have no deviation -> std=0 --> set that to 1 so that no variation is accounted for
        #self.x_std[std_0] = 1.0
        self.x_prime = (self.x - self.x_mean) / self.x_std

        # normalize y within scope
        self.y_mean = self.y.mean(axis=0)
        self.y_std = self.y.std(axis=0)
        # print(f"shape of y_std: {self.y_std}")

        self.y_prime = (self.y - self.y_mean) / self.y_std
        # print(f"y prime: {self.y_prime}")
        # print(f"x std: {self.x_std}")

    def __len__(self): # return number of seq
        return len(self.valid_idxs) # number of seq slices with removed NAN 
    
    def __getitem__(self, idx): # seq x means that check if all x has no NaN
        i = self.valid_idxs[idx]
        x_seq = self.x_prime[i : i + self.seq_len] # returns the seq of [index] position
        y_val = self.y_prime[i + self.seq_len] # returns corr true y of [index] seq

     #   print(f"getitem tensor: {torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)}")

        return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)

# Univariate LSTM Model using Dew Point

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers): # pass hyperparams through init
        super().__init__() ### WHAT DIMENSION SHOULD HIDDEN STATE BE??

        self.input_size = input_size
        self.hidden_size = hidden_size # x_shape
        self.num_layers = num_layers
        self.output_size = output_size

        self.LSTM = nn.LSTM(input_size, hidden_size, num_layers=num_layers, bias=True, batch_first=True, dropout=0.0)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x): # for each forward feed of a mini batch of x data
        # one hidden state per layer -> shape of hidden cell has 2; each cell has 
        h_0 = None # torch.zeros((num_layers, batch_size, hidden_size)) # num layers = layers stacked on each other
        c_0 = None # torch.zeros((num_layers, batch_size, hidden_size)) # (N,L,H in) -> (batch_size, seq_len, input_size)
        # initialized hidden and cell states to pass through nn.LSTM

       # print(f"shape h0 {h_0.shape}")
       # print(f"shape c0: {c_0.shape}")
      #  print(x.shape)

        output, (h_n, c_n) = self.LSTM(x) # tensor? of outputs and last hidden state and cell state
        fin_output = output[:, -1, :]
        pred_y = self.fc(fin_output)
        #print(f"shape of y pred: {pred_y.shape}")

        return pred_y.squeeze(-1) # so that pred_y same size as input_size -> scalar

def train(model, train_dloader, optimizer, loss_fn, epochs): # Prints acc and loss metrics
    # Set to train mode
    model.train() # model already has established attributes when instantiated, no need to pass them again

    loss_sum, acc_sum = [], []
    loss_list = []
    for epoch in range(epochs):

############ Append loss to a list, return loss list; per epoch

######## Considering the shape of x -> (64, 12, 6) how to account for the sequences?
        for batch, (x, Y) in enumerate(train_dloader): # feed in data samples slice groups one at a time; make predictions over slides of data samples  
            optimizer.zero_grad()

            y = model(x)

            loss = loss_fn(y, Y)
            loss.backward()
            optimizer.step()
            accuracy = acc(y, Y)
            acc_sum.append(accuracy)
            
            loss_sum.append(loss)
            # if batch % 16 == 0: # print pred y and true y every 8 times per epoch
            #     y_cel, Y_cel = de_normalize(y, Y) # de normalize; convert to celcius
            #     print(f"Predicted temp: {y_cel} C Actual temp: {Y_cel} C")
        avg_loss = sum(loss_sum) / len(loss_sum)
        avg_loss = avg_loss.detach()
        loss_list.append(avg_loss)

        print(f"Avg loss: {avg_loss}") # avg loss per epoch

    return model, loss_list # trained model

def test(model, X_dloader, loss_fn):
    model.eval()

    loss_sum, acc_sum = [], []
    pred_true_y = []

    # stacked 3d tensor
    pred, true = [], []

    # tensors of shape (64, 4) -> column index refers to the feature vector

    # list of tuples -> true, actual

    with torch.no_grad():
        for batch, (X, Y) in enumerate(X_dloader):
            y = model(X) # define hidden_size and out_size -> size of x_slice?, y output size
            loss = loss_fn(y, Y)
            loss_sum.append(loss)
            accuracy = acc(y, Y)
            acc_sum.append(accuracy)

            y_cel, Y_cel = de_normalize(y, Y) # passes in batched y; also batched Y -> equal dims
            pred_true_y.append((y_cel, Y_cel))

             ######## tensor size [30, 4] not compatible for stacking -> account for that
            if y.shape[0]!=64: # not compatibble shape -> look at rows of a batch
                pred.append(y) # append (64, 4) pred / true tensor to list 
                true.append(Y)

        # print(f"pred y and true Y size: {y_cel.shape}")
        # print(f"Predicted temp: {y_cel} C Actual temp: {Y_cel} C")
    compare(pred, true, epochs)
    print(f"Avg Loss: {sum(loss_sum) / len(loss_sum)}")
        
    print(f"Predicted Temp\tActual Temp\tPredicted Dewpt\tActual Dewpt\tPredicted Rain\tActual Rain\tPredicted Rhum\tActual Rhum")
    for i, pred_true in enumerate(pred_true_y):
        y, Y = pred_true # unpack y_cel, Y_cel tuple -> batch of (64,4); for multivariate -> y, Y have multiple feats
        for i in range(y.shape[0]): # for each row in single tensor y with dim (64, 4)
            if i % 128 == 0:
                print(f"{y[i, 0]}˚C\t{Y[i, 0]}˚C\t{y[i, 1]}\t{Y[i, 1]}\t{y[i, 2]}\t{Y[i, 2]}\t{y[i, 3]}\t{Y[i, 3]}")
    
    return pred_true_y

def acc(y, Y, tolerance=0.1):  # tolerance is in normalized units; accounts for the decimals
     correct = (torch.abs(y - Y) < tolerance).sum().item()
     accuracy = correct / len(Y)
     return accuracy

def de_normalize(y_prime, Y_prime): 
    # z score is y_prime

    y_prime.detach().numpy()
    Y_prime.detach().numpy()
#    print(f"shape y_prime: {np.shape(y_prime)} shape Y_prime: {np.shape(Y_prime)}")
    y_std = train_dataset.y_std # access normalization attributes from IrishDataset class
#    print(f"shape y_std: {np.shape(y_std)}")
    y_mean = train_dataset.y_mean
    y = (y_prime * y_std) + y_mean
    Y = (Y_prime * y_std) +y_mean
    
    return y, Y

def metrics_plot(epochs, loss_list): # plot loss curve
    
    plt.plot(np.array([epoch for epoch in range(epochs)]), np.array(loss_list))
    plt.show()
    plt.xlabel('Number of Epochs')
    plt.ylabel('Loss Value')

def compare(y_list, Y_list, epochs): # comparing pred and true values; for each feature
# feed in lists of batch pred / true separated tensors
    y_stack = torch.stack(y_list)
    Y_stack = torch.stack(Y_list)

# sep by features
    for feat in range(feature_cols):
        feat_diff = y_stack[:feat] - Y_stack[:feat] # corr pred and true
        plt.plot(np.array(epochs), np.array(feat_diff.detach()))
        plt.show()
        plt.xlabel('Number of Epochs')
        plt.ylabel(f"Difference Between Pred / Actual for {feature_cols[feat]}")

    # plot comparison graphs
    

if __name__ == "__main__":
    
    # Preprocess data
    df, feature_cols, target_cols = preprocess()
    
    # Split Data -> train, test
    train_spl_len = int(len(df) * 0.6)
    test_spl_len = int(len(df) * 0.4)
    train_df, test_df = df.iloc[train_spl_len:].copy(deep=False), df.iloc[test_spl_len:].copy(deep=False)

    # dataframe directly split

    # Instantiate dataset from IrishDataset class; data is normalized
    train_dataset = IrishDataset(train_df, feature_cols, target_cols, seq = 12) # instantiating dataset of IrishDataset class
    test_dataset = IrishDataset(test_df, feature_cols, target_cols, seq = 12)

    #print(train_dataset[0])
    batch_size = 64
    train_dloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    test_dloader = DataLoader(test_dataset, batch_size = batch_size, shuffle = True)
    
    # Hyperparams
    input_size = len((train_dataset.__getitem__(1))[0][0]) # number of features in input -> feat cols
    hidden_size = 6
    num_layers = 2
    output_size = input_size # multivariate, classify all features

    model = LSTM(input_size, hidden_size, output_size, num_layers) # how to include that they are in batches of 64
    # instantiated model so that the LSTM attribute has been fed the params needed

    # Define epochs, optimizer, loss fn
    epochs = int(input("Epochs: "))
    print("Loading optimizer and loss function...")
    my_optimizer = optim.SGD(model.parameters(), lr=0.08)
    my_lossfn = nn.L1Loss(size_average=None, reduce=None, reduction='mean')

    #print(f"valid indexes where no NAN {(dataset.valid_idxs)}")
    # Train Data over num of training epochs; shuffle dataset for training
    print("Training...")

    model, loss_list = train(model, train_dloader, my_optimizer, my_lossfn, epochs)

    print("Testing...")
    test(model, test_dloader, my_lossfn)

    # Plot loss curve
    metrics_plot(epochs, loss_list)
