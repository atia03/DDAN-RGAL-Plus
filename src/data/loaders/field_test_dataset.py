from .source_dataset import SourceDataset


class FieldTestDataset(SourceDataset):
    allowed = {"target_validation", "field_test", "plantdoc_benchmark"}
