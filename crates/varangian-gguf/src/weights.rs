//! Opening a file and copying weights out of it.

use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

use varangian_core::{Error, Header, Result, TensorInfo};

use crate::reader;

const PIECE: usize = 4 << 20;

/// An open model file with a checked header. No weights have been read yet.
#[derive(Debug)]
pub struct GgufFile {
    file: File,
    header: Header,
    buffer: Vec<u8>,
}

impl GgufFile {
    /// Opens the file and checks its whole header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let header = reader::read_header(BufReader::new(&file), len).map_err(shorter)?;
        Ok(Self { file, header, buffer: Vec::new() })
    }

    /// Settings and tensor list.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Copies a tensor in pieces. `sink` gets each piece with its offset in
    /// the tensor, in order. `tensor` must come from this file's header.
    pub fn copy(
        &mut self,
        tensor: &TensorInfo,
        mut sink: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.buffer.resize(PIECE, 0);
        self.file.seek(SeekFrom::Start(tensor.offset))?;
        let mut done = 0;
        while done < tensor.bytes {
            let n = (tensor.bytes - done).min(PIECE as u64) as usize;
            self.file.read_exact(&mut self.buffer[..n]).map_err(|e| shorter(e.into()))?;
            sink(done, &self.buffer[..n])?;
            done += n as u64;
        }
        Ok(())
    }
}

/// Every read was checked against the file's size, so reaching the end means
/// that the file changed.
fn shorter(error: Error) -> Error {
    match error {
        Error::Io(e) if e.kind() == ErrorKind::UnexpectedEof => {
            Error::InvalidFile("the file became shorter while it was being read".into())
        }
        e => e,
    }
}
