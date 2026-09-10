class ActivationCaption:
    def __init__(self, model, target_layers, capture_input=True, reshape_transform=None):
        self.model = model
        self.activations = []
        self.handles = []
        self.capture_input = capture_input
        self.reshape_transform = reshape_transform
        for target_layer in target_layers:
            self.handles.append(
                target_layer.register_forward_hook(self.save_activation))

    def save_activation(self, module, input, output):
        if self.capture_input:
            activation = input
        else:
            activation = output


        if self.reshape_transform is not None:
            activation = self.reshape_transform(activation)
        self.activations.append(activation)

    def __call__(self, x, *args, **kwargs):
        self.activations = []
        return self.model(x, *args, **kwargs)

    def release(self):
        for handle in self.handles:
            handle.remove()

