import sys
import openroad

print("OpenROAD Python available")
print("Python version:",sys.version)

for module in ["numpy","torch","torch_geometric","ptd_gnn"]:
    try:
        m=__import__(module)
        print(module,"OK",getattr(m,"__version__",""))
    except Exception as e:
        print(module,"ERROR",str(e))
