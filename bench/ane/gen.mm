#include <string>
#include <cstdio>
std::string gen(int M, int K, int N) {
    char buf[8192];
    snprintf(buf, sizeof(buf),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x_raw) {\n"
        "        tensor<int32, [4]> perm_in = const()[name=string(\"pi\"), val=tensor<int32, [4]>([0,3,2,1])];\n"
        "        tensor<fp16, [1, %d, 1, %d]> x = transpose(perm=perm_in, x=x_raw)[name=string(\"xT\")];\n"
        "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        "        tensor<fp16, [%d,%d,1,1]> W = const()[name=string(\"W\"), val=tensor<fp16, [%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n"
        "        tensor<fp16, [1,%d,1,%d]> y_raw = conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=W,x=x)[name=string(\"y\")];\n"
        "        tensor<int32, [4]> perm_out = const()[name=string(\"po\"), val=tensor<int32, [4]>([0,3,2,1])];\n"
        "        tensor<fp16, [1, %d, 1, %d]> y = transpose(perm=perm_out, x=y_raw)[name=string(\"yT\")];\n"
        "    } -> (y);\n}\n",
        N, K, K, N, M, K, M, K, M, N, N, M);
    return buf;
}
