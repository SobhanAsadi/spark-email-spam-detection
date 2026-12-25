import java.io.File;
import java.io.IOException;
import org.apache.hadoop.fs.*;
import org.apache.hadoop.fs.permission.FsPermission;

/** Project-local file: adapter for Windows without winutils or hadoop.dll. */
public class WindowsLocalFS extends LocalFileSystem {
    public WindowsLocalFS() { super(new WindowsRaw()); }

    static class WindowsRaw extends RawLocalFileSystem {
        @Override public FileStatus[] listStatus(Path path) throws IOException {
            File dir = pathToFile(path);
            if (!dir.isDirectory()) return new FileStatus[]{getFileStatus(path)};
            File[] files = dir.listFiles();
            if (files == null) throw new IOException("Cannot list " + path);
            FileStatus[] result = new FileStatus[files.length];
            for (int i = 0; i < files.length; i++)
                result[i] = getFileStatus(new Path(files[i].toURI()));
            return result;
        }

        @Override public void setPermission(Path path, FsPermission mode) {
            // Local files inherit Windows ACLs. POSIX chmod requires winutils.
        }
    }
}
