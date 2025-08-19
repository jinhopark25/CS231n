class CrossValidation:
  import copy
  """
  This is a class for parameter tuning test.
  """

  def __init__(self): # model
    self.test_results = {}
    self.best_model = []
    self.best_lr = None
    self.hyperparameters = {}

  def batchnorm_test(self, channels=(3,32,16,8), kernel_sizes=(3,3,3)):
    best_val_acc = 0
    val_acc_history = []
    best_model = None
    self.hyperparameters["Batchnorm on and off"] = [True,False]

    for batch_norm in [True,False]:
      model = CNMB(channels, kernel_sizes,10, max_pooling=True, batch_norm=batch_norm)
      optimizer = optim.Adam(model.parameters(), lr=1e-3)
      scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=1)

      train_part34(model, optimizer, scheduler = scheduler)

      val_acc = check_accuracy_part34(loader_val,model)
      val_acc_history.append(val_acc)
      if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model = model
        self.best_bn = batch_norm

    self.test_results["Batchnorm on and off"] = val_acc_history
    self.best_model.append(best_model)

  def pooling_test(self, channels=(3,32,16,8), kernel_sizes=(3,3,3)):
    best_val_acc = 0
    val_acc_history = []
    best_model = None
    self.hyperparameters["Pooling on and off"] = [True,False]

    for pool in [True,False]:
      model = CNMB(channels, kernel_sizes,10, max_pooling=pool)
      optimizer = optim.Adam(model.parameters(), lr=1e-3)
      scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=1)

      train_part34(model, optimizer, scheduler = scheduler)

      val_acc = check_accuracy_part34(loader_val,model)
      val_acc_history.append(val_acc)
      if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model = model
        self.best_pool = pool

    self.test_results["Pool on and off"] = val_acc_history
    self.best_model.append(best_model)

  def depth_sweep(self, depths):

    best_val_acc = 0
    val_acc_history = []
    best_model = None
    self.hyperparameters["Layer depth sweep"] = depths

    for depth in depths:

      channels = tuple(int(32 / 2**i) for i in range(depth))
      channels = (3, *channels)
      kernel_sizes = (3,)*depth

      model = CNMB(channels,kernel_sizes,10)
      optimizer = optim.Adam(model.parameters(), lr=1e-3)
      scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=1)


      train_part34(model, optimizer, scheduler = scheduler)

      val_acc = check_accuracy_part34(loader_val,model)
      val_acc_history.append(val_acc)
      if val_acc > best_val_acc:
         best_val_acc = val_acc
         best_model = model
         self.best_depth = depth

    self.test_results["Depth sweep"] = val_acc_history
    self.best_model.append(best_model)

  def lr_sweep(self, lrs):

    best_val_acc = 0
    val_acc_history = []
    best_model = None
    self.hyperparameters["Learning rate sweep"] = lrs

    for lr in lrs:

      model = ThreeLayerConvNet(3,5,3,10)
      optimizer = optim.Adam(model.parameters(), lr=lr)
      scheduler = self.ExponentialLR(optimizer, gamma=1)

      train_part34(model, optimizer, scheduler = scheduler)

      val_acc = check_accuracy_part34(loader_val,model)
      val_acc_history.append(val_acc)
      if val_acc > best_val_acc:
         best_val_acc = val_acc
         best_model = model
         self.best_lr = lr

    self.test_results["Learning rate sweep"] = val_acc_history
    self.best_model.append(best_model)


  def filter_size_sweep(self, filter_sizes, target_channel):

    best_val_acc = 0
    val_acc_history = []
    best_model = None
    self.hyperparameters["Filter size of convolution layer %s, swept across %s" %(target_channel, filter_sizes)] = filter_sizes

    for filter_size in filter_sizes:
      model = ThreeLayerConvNet(3,5,3,10)
      lr = 1e-3 if self.best_lr is None else self.best_lr
      optimizer = optim.Adam(model.parameters(), lr=1e-3)
      scheduler = self.ExponentialLR(optimizer, gamma=1)

      if target_channel == 1:
        model.conv_1.kernel_size = filter_size
      elif target_channel == 2:
        model.conv_2.kernel_size = filter_size
      train_part34(model, optimizer, scheduler = scheduler)
      val_acc = check_accuracy_part34(loader_val,model)
      val_acc_history.append(val_acc)
      if val_acc > best_val_acc:
         best_val_acc = val_acc
         best_model = model
    self.test_results["Filter size of convolution layer %s, swept across %s" %(target_channel, filter_sizes)] = val_acc_history
    self.best_model.append(best_model)


 # in_channel, channel_1, channel_2, num_classes