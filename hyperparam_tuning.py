first_layer_num_channels = []
second_layer_num_channels = []
first_layer_filter_sizes = []
second_layer_filter_sizes = []
depth = []
num_channel_each_layer = []
batch_norm_applied = []
max_pooling_applied = []
num_affine_layer = []
independent_variable = []
control_variable = []
validation_result = []
test_ids = []
learning_decay = []
test_number = 0

# Test Baseline


channels = (3,32,16)
kernel_sizes = (5,3)
num_affine = 1
max_pooling = False
batch_norm = False

independent_variable.append(np.nan)
control_variable.append(np.nan)

first_layer_num_channels.append(channels[1])
second_layer_num_channels.append(channels[2])
first_layer_filter_sizes.append(kernel_sizes[0])
second_layer_filter_sizes.append(kernel_sizes[1])
depth.append(len(channels)-1)
num_channel_each_layer.append(channels[0:])
max_pooling_applied.append(max_pooling)
batch_norm_applied.append(batch_norm)
num_affine_layer.append(num_affine)


model = CNMB(channels, kernel_sizes, num_affine =num_affine, max_pooling=max_pooling, batch_norm=batch_norm)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=1)

train_part34(model, optimizer, scheduler = scheduler)

val_acc = check_accuracy_part34(loader_val,model)
validation_result.append(val_acc)

test_ids.append('ref')

# Test A: changing the first layer channel number

test_number = 0
test_id = "A"

for i in [1,4,8,16,64]:
  channels = (3,i,16)
  kernel_sizes = (5,3)
  num_affine = 1
  max_pooling = False
  batch_norm = False

  independent_variable.append("Second layer channel number")
  control_variable.append("First layer channel number, first layer filter size, second layer filter size, depth at 2, max pool not applied, batch norm not applied, # of affine layer: 1")

  first_layer_num_channels.append(channels[1])
  second_layer_num_channels.append(channels[2])
  first_layer_filter_sizes.append(kernel_sizes[0])
  second_layer_filter_sizes.append(kernel_sizes[1])
  depth.append(len(channels)-1)
  num_channel_each_layer.append(channels[0:])
  max_pooling_applied.append(max_pooling)
  batch_norm_applied.append(batch_norm)
  num_affine_layer.append(num_affine)



  model = CNMB(channels, kernel_sizes, num_affine =num_affine, max_pooling=max_pooling, batch_norm=batch_norm)
  optimizer = optim.Adam(model.parameters(), lr=1e-3)
  scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=1)

  train_part34(model, optimizer, scheduler = scheduler)

  val_acc = check_accuracy_part34(loader_val,model)
  validation_result.append(val_acc)
  test_ids.append(test_id+str(test_number))
  test_number += 1