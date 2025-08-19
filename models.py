class CNMB(nn.Module):

    """
    This is a convolutional neural network model with variable depth, channel numbers, filter sizes, and kernel sizes.
    You can also turn on or off max pooling and batch normaliation.
    """


    def __init__(self, hidden_channels, kernel_sizes, num_affine = 1, p=0, max_pooling=False, batch_norm =False):
        super().__init__()
        ########################################################################
        # TODO: Set up the layers you need for a three-layer ConvNet with the  #
        # architecture defined above.                                          #
        ########################################################################
        # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        torch.manual_seed(0)
        num_hidden_channels = len(hidden_channels)-1
        self.num_hidden_channels = num_hidden_channels
        self.max_pooling = max_pooling
        self.batch_norm = batch_norm
        self.dropout = p
        num_classes = 10
        self.num_affine = num_affine

        num_pooled = 0 if max_pooling == False else num_hidden_channels
        D = int(hidden_channels[-1]*2**10/2**(2*num_pooled)) # Predefined dimension. For an image with 32 by 32 size.
        D1 = int(D/4)
        D2 = int(D/2)
        ################# Define layers ###########################################


        if p: # p is non zero then lines below are executed.
            self.dropout_1 = nn.Dropout(p=p)
            self.dropout_2 = nn.Dropout(p=p)
            self.dropout_3 = nn.Dropout(p=p)
            self.dropout_4 = nn.Dropout(p=p)
            self.dropout_5 = nn.Dropout(p=p)
            self.dropout_6 = nn.Dropout(p=p)
            self.dropout_7 = nn.Dropout(p=p)

        if num_hidden_channels >= 1:
            self.conv_1 = nn.Conv2d(in_channels = hidden_channels[0] ,out_channels = hidden_channels[1], kernel_size=(kernel_sizes[0],kernel_sizes[0]),padding=int((kernel_sizes[0]-1)/2))
        if num_hidden_channels >= 2:
            self.conv_2 = nn.Conv2d(in_channels = hidden_channels[1] ,out_channels = hidden_channels[2], kernel_size=(kernel_sizes[1],kernel_sizes[1]),padding=int((kernel_sizes[1]-1)/2))
        if num_hidden_channels >= 3:
            self.conv_3 = nn.Conv2d(in_channels = hidden_channels[2] ,out_channels = hidden_channels[3], kernel_size=(kernel_sizes[2],kernel_sizes[2]),padding=int((kernel_sizes[2]-1)/2))
        if num_hidden_channels >= 4:
            self.conv_4 = nn.Conv2d(in_channels = hidden_channels[3] ,out_channels = hidden_channels[4], kernel_size=(kernel_sizes[3],kernel_sizes[3]),padding=int((kernel_sizes[3]-1)/2))
        if num_hidden_channels >= 5:
            self.conv_5 = nn.Conv2d(in_channels = hidden_channels[4] ,out_channels = hidden_channels[5], kernel_size=(kernel_sizes[4],kernel_sizes[4]),padding=int((kernel_sizes[4]-1)/2))

        if num_affine == 1:
          self.fc1 = nn.Linear(in_features = D, out_features = num_classes) # 6-th layer. D is 128
        if num_affine == 2:
          self.fc1 = nn.Linear(in_features = D, out_features = D1) # 6-th layer. D is 128
          self.fc2 = nn.Linear(in_features = D1, out_features = num_classes) # 7-th layer
        if num_affine == 3:
          self.fc1 = nn.Linear(in_features = D, out_features = D1) # 6-th layer. D is 128
          self.fc2 = nn.Linear(in_features = D1, out_features = D2) # 7-th layer
          self.fc3 = nn.Linear(in_features = D2, out_features = num_classes) # 8-th layer

        self.bn1 = nn.BatchNorm2d(hidden_channels[0])
        if num_hidden_channels >= 1:
            self.bn2 = nn.BatchNorm2d(hidden_channels[1])
        if num_hidden_channels >= 2:
            self.bn3 = nn.BatchNorm2d(hidden_channels[2])
        if num_hidden_channels >= 3:
            self.bn4 = nn.BatchNorm2d(hidden_channels[3])
        if num_hidden_channels >= 4:
            self.bn5 = nn.BatchNorm2d(hidden_channels[4])

        if num_affine >= 1:
          self.bnaff1 = nn.BatchNorm1d(D)
        if num_affine >= 2:
          self.bnaff2 = nn.BatchNorm1d(D1)
        if num_affine >= 3:
          self.bnaff3 = nn.BatchNorm1d(D2)

        ################## Kaiming initialize the weights ############################

        # nn.init.kaiming_normal_(self.conv_1.weight)
        # nn.init.kaiming_normal_(self.conv_2.weight)
        # nn.init.kaiming_normal_(self.fc.weight)

        pass

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        ########################################################################
        #                          END OF YOUR CODE                            #
        ########################################################################

    def forward(self, x):
        scores = None
        ########################################################################
        # TODO: Implement the forward function for a 3-layer ConvNet. you      #
        # should use the layers you defined in __init__ and specify the        #
        # connectivity of those layers in forward()                            #
        ########################################################################
        # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        x = x.to(device=device, dtype=dtype)

        # Layer 1

        if self.num_hidden_channels >= 1:
            if self.batch_norm:
              x = self.bn1(x)
            x = F.relu(x)
            x = self.conv_1(x)
            if self.max_pooling:
                x = F.max_pool2d(x, kernel_size =2)
            if self.dropout:
                x = self.dropout_1(x)

        # Layer 2

        if self.num_hidden_channels >= 2:
            if self.batch_norm:
                x = self.bn2(x)
            x = F.relu(x)
            x = self.conv_2(x)
            if self.max_pooling:
                x = F.max_pool2d(x, kernel_size =2)
            if self.dropout:
                x = self.dropout_2(x)


        # Layer 3

        if self.num_hidden_channels >= 3:
          if self.batch_norm:
              x = self.bn3(x)
          x = F.relu(x)
          x = self.conv_3(x)
          if self.max_pooling:
              x = F.max_pool2d(x, kernel_size =2)
          if self.dropout:
              x = self.dropout_3(x)


        # Layer 4
        if self.num_hidden_channels >= 4:
          if self.batch_norm:
              x = self.bn4(x)
          x = F.relu(x)
          x = self.conv_4(x)
          if self.max_pooling:
              x = F.max_pool2d(x, kernel_size =2)
          if self.dropout:
              x = self.dropout_4(x)

        # Layer 5
        if self.num_hidden_channels >= 5:
          if self.batch_norm:
              x = self.bn5(x)
          x = F.relu(x)
          x = self.conv_5(x)
          if self.max_pooling:
              x = F.max_pool2d(x, kernel_size =2)
          if self.dropout:
              x = self.dropout_5(x)





        # x1 = self.dropout_1(F.max_pool2d(F.relu(self.conv_1(self.bn1(x))), kernel_size = 2))
        # x2 = self.dropout_2(F.max_pool2d(F.relu(self.conv_2(self.bn2(x1))), kernel_size = 2))
        # x3 = self.dropout_3(F.max_pool2d(F.relu(self.conv_3(self.bn3(x2))), kernel_size = 2))
        # x4 = self.dropout_4(F.max_pool2d(F.relu(self.conv_4(self.bn4(x3))), kernel_size = 2))
        # x5 = self.dropout_5(F.relu(self.conv_5(self.bn5(x4))))


        x = flatten(x)

        if self.num_affine >= 1:
          scores = self.fc1(self.bnaff1(x))
        if self.num_affine >= 2:
          scores = self.fc2(self.bnaff2(scores))
        if self.num_affine >= 3:
          scores = self.fc3(self.bnaff3(scores))

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        ########################################################################
        #                             END OF YOUR CODE                         #
        ########################################################################
        return scores