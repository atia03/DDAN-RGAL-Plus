from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic


def check():
    with TemporaryDirectory(dir=".") as folder:
        src, dst = [str(Path(folder) / f"{name}.onnx") for name in ("float", "int8")]

        class MatrixProduct(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "weight", torch.linspace(-0.2, 0.2, 64).reshape(16, 4)
                )

            def forward(self, x):
                return x @ self.weight

        model = MatrixProduct().eval()
        x = torch.linspace(-1, 1, 32).reshape(2, 16)
        torch.onnx.export(
            model,
            x,
            src,
            input_names=["x"],
            opset_version=18,
            dynamo=True,
            verbose=False,
        )
        onnx.checker.check_model(src)
        expected = model(x).detach().numpy()

        def infer(path, tolerance):
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            actual = session.run(None, {"x": x.numpy()})[0]
            np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=1e-5)
            return float(np.abs(actual - expected).max())

        baseline = infer(src, 1e-5)
        quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
        graph = onnx.load(dst).graph
        assert any(node.op_type == "MatMulInteger" for node in graph.node)
        assert any(w.data_type == onnx.TensorProto.INT8 for w in graph.initializer)
        return dict(
            float_max_error=baseline,
            int8_max_error=infer(dst, 0.03),
            providers=ort.get_available_providers(),
        )


if __name__ == "__main__":
    print(check())
