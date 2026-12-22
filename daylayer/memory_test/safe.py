import pickle,gzip,io
class U(pickle.Unpickler):          # labels come from an unofficial copy: only plain table types may be loaded
    OK=('pandas.','numpy.','numpy')
    def find_class(s,m,n):
        if m in('builtins','__builtin__') and n in('slice','set','frozenset','list','dict','tuple','int','float','str','bytearray','complex','range'):return super().find_class('builtins',n)
        if m.split('.')[0] in('pandas','numpy') and n not in('eval','read_pickle','exec','system','load','fromfile','memmap'):
            return super().find_class(m,n)
        if (m,n) in(('_codecs','encode'),('copyreg','_reconstructor'),('functools','partial')):return super().find_class(m,n)
        raise pickle.UnpicklingError(f'{m}.{n}')
load=lambda p:U(io.BytesIO(gzip.open(p).read())).load()
