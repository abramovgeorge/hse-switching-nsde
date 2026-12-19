class EmptyWriter:
    def __init__(self, logger, project_config, **kwargs):
        pass

    def set_step(self, step, mode="train"):
        pass

    def add_scalar(self, scalar_name, scalar):
        pass

    def add_checkpoint(self, checkpoint_path, save_dir):
        pass
