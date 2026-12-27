import runpy, sys; sys.argv = ["export_onnx.py"] + sys.argv[1:]; runpy.run_path(__import__("os").path.join(__import__("os").path.dirname(__file__), "export_onnx.py"), run_name="__main__")
