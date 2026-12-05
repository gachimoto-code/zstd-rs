//! フレーム・ブロックの復号と公開 API。
//!
//! Zstandard フレーム (RFC 8878 Section 3.1.1) と skippable フレーム
//! (RFC 8878 Section 3.1.2) を復号し、エントロピー符号 (Section 4) と
//! 辞書 (Section 5) も扱う。
//!
//! 公開 API は 2 種類ある。
//!
//! - [`decode`]: 一括復号。入力全体を新しい `Vec` に展開する
//! - [`Decoder`]: バッファを使い回す復号器。追記先の `output` と
//!   追記バイト数の上限を指定でき、`output` が上限を超えて伸びることはない
//!
//! 設計上の方針:
//!
//! - 各フレームは独立しているため、マッチの参照先は同じフレーム内の
//!   既復号データと、渡された辞書の内容である。リングバッファは不要である
//! - 入力サイズ由来の値を使った事前割り当て (`Vec::with_capacity`) は行わない
//!   (破損入力による過大なメモリ確保を防ぐため。shiguredo-rust 規約)
//! - 辞書 (RFC 8878 Section 5) を使う場合は
//!   [`decode_using_dictionary`] / [`Decoder::decompress_using_dictionary`]
//!   に渡す。フレームの Dictionary_ID が 0 以外なのに辞書が無い、
//!   または ID が一致しない場合はエラーになる
//!
use alloc::vec::Vec;

use crate::bit_reader::BackwardBitReader;
use crate::dictionary::Dictionary;
use crate::error::Error;
use crate::fse::{self, FseTable};
use crate::huffman::{self, HuffmanTable};
use crate::xxhash;

/// 出力バッファをまとめて確保する単位。
///
/// ブロックごとに細かく再確保すると、WebAssembly の線形メモリが
/// 拡張を繰り返して増えるため、ある程度の量をまとめて予約する。
const OUTPUT_RESERVE_CHUNK: usize = 4 * 1024 * 1024;

/// Zstandard フレームのマジックナンバー (RFC 8878 Section 3.1.1)。
const FRAME_MAGIC: u32 = 0xFD2F_B528;
/// skippable フレームのマジックナンバー範囲 (RFC 8878 Section 3.1.2)。
const SKIPPABLE_MAGIC_MIN: u32 = 0x184D_2A50;
const SKIPPABLE_MAGIC_MAX: u32 = 0x184D_2A5F;
/// ブロックの最大サイズ (RFC 8878 Section 3.1.1.2.4)。
const BLOCK_MAX_SIZE: usize = 128 * 1024;
/// 本デコーダが許容するウィンドウサイズの上限。
///
/// RFC 8878 は Window_Descriptor で最大 2^41 + 7 * 2^38 までを許すが、
/// オフセットコードの実用上限 (31 ビット) と DoS 防止の観点から
/// 2^31 (2GB) までに制限する (デコーダは対応範囲を自由に決められる:
/// RFC 8878 Section 3.1.1.1.2)。
const MAX_WINDOW_SIZE: u64 = 1 << 31;

/// 相互運用のために推奨されるウィンドウサイズの上限。
///
/// RFC 8878 Section 3.1.1.1.2 は、デコーダが 8 MB まで対応し、エンコーダが
/// それより大きなウィンドウを要求しないことを推奨している。本クレートの
/// エンコーダはこれより小さい窓しか要求しない。Parquet のページを読むときは
/// [`Decoder::set_max_window_size`] にこの値を渡すと、それより大きな窓の
/// フレームを拒否できる。
pub const RECOMMENDED_MAX_WINDOW_SIZE: u64 = 8 * 1024 * 1024;

/// 4 ストリーム形式を使える最小のリテラル数
/// (RFC 8878 Section 3.1.1.3.1.6、Errata 7297 の訂正)。
const MIN_LITERALS_FOR_4_STREAMS: usize = 6;

/// リテラル長コードのベース値 (RFC 8878 Section 3.1.1.3.2.1.1 Table 16)。
const LITERALS_LENGTH_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, //
    16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, //
    8192, 16384, 32768, 65536,
];

/// リテラル長コードの追加ビット数 (RFC 8878 Section 3.1.1.3.2.1.1 Table 16)。
const LITERALS_LENGTH_EXTRA_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
    1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, //
    13, 14, 15, 16,
];

/// 一致長コードのベース値 (RFC 8878 Section 3.1.1.3.2.1.1 Table 17)。
const MATCH_LENGTH_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, //
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, //
    35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, //
    4099, 8195, 16387, 32771, 65539,
];

/// 一致長コードの追加ビット数 (RFC 8878 Section 3.1.1.3.2.1.1 Table 17)。
const MATCH_LENGTH_EXTRA_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, //
    12, 13, 14, 15, 16,
];

/// リテラル長コードの最大値。
const MAX_LITERALS_LENGTH_CODE: usize = 35;
/// 一致長コードの最大値。
const MAX_MATCH_LENGTH_CODE: usize = 52;
/// オフセットコードの最大値。
///
/// RFC 8878 Section 3.1.1.3.2.1.1 は参照デコーダが 31 まで対応すると
/// 明記しており、これに合わせる (ウィンドウ上限 2^31 をカバーできる)。
const MAX_OFFSET_CODE: usize = 31;

/// シーケンス種別ごとの FSE テーブル仕様。
struct SequenceTableSpec {
    /// 最大コード値
    max_code: usize,
    /// FSE_Compressed モードの accuracy log 上限
    /// (RFC 8878 Section 3.1.1.3.2.1: LL/ML は 9、OF は 8)
    max_accuracy_log: u8,
    /// Predefined モードの既定分布 (RFC 8878 Section 3.1.1.3.2.2)
    default_distribution: &'static [i16],
    /// 既定分布の accuracy log
    default_accuracy_log: u8,
}

const LITERALS_LENGTH_TABLE_SPEC: SequenceTableSpec = SequenceTableSpec {
    max_code: MAX_LITERALS_LENGTH_CODE,
    max_accuracy_log: 9,
    default_distribution: &fse::LITERALS_LENGTH_DEFAULT_DISTRIBUTION,
    default_accuracy_log: 6,
};

const OFFSET_TABLE_SPEC: SequenceTableSpec = SequenceTableSpec {
    max_code: MAX_OFFSET_CODE,
    max_accuracy_log: 8,
    default_distribution: &fse::OFFSET_CODES_DEFAULT_DISTRIBUTION,
    default_accuracy_log: 5,
};

const MATCH_LENGTH_TABLE_SPEC: SequenceTableSpec = SequenceTableSpec {
    max_code: MAX_MATCH_LENGTH_CODE,
    max_accuracy_log: 9,
    default_distribution: &fse::MATCH_LENGTH_DEFAULT_DISTRIBUTION,
    default_accuracy_log: 6,
};

/// ブロック種別 (RFC 8878 Section 3.1.1.2.2 Table 10)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockType {
    Raw,
    Rle,
    Compressed,
}

impl BlockType {
    fn from_value(value: u32) -> Result<Self, Error> {
        match value {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Rle),
            2 => Ok(Self::Compressed),
            _ => Err(Error::BadBlockHeader),
        }
    }
}

/// リテラルブロック種別 (RFC 8878 Section 3.1.1.3.1.1 Table 13)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiteralsBlockType {
    Raw,
    Rle,
    Compressed,
    Treeless,
}

impl LiteralsBlockType {
    fn from_value(value: u32) -> Result<Self, Error> {
        match value {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Rle),
            2 => Ok(Self::Compressed),
            3 => Ok(Self::Treeless),
            _ => Err(Error::BadLiteralsSection),
        }
    }
}

/// シーケンス符号化モード (RFC 8878 Section 3.1.1.3.2.1 Table 15)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SequenceCompressionMode {
    Predefined,
    Rle,
    FseCompressed,
    Repeat,
}

impl SequenceCompressionMode {
    fn from_value(value: u32) -> Result<Self, Error> {
        match value {
            0 => Ok(Self::Predefined),
            1 => Ok(Self::Rle),
            2 => Ok(Self::FseCompressed),
            3 => Ok(Self::Repeat),
            _ => Err(Error::BadSequencesSection),
        }
    }
}

/// フレームヘッダの解析結果。
struct FrameHeader {
    /// ウィンドウサイズ (single segment の場合は Frame_Content_Size)
    window_size: u64,
    /// 宣言された辞書 ID (未指定なら None、0 は「辞書不要」の意味)
    dictionary_id: Option<u32>,
    /// 宣言された復号後サイズ (未指定なら None)
    content_size: Option<u64>,
    /// チェックサムの有無
    has_checksum: bool,
    /// ヘッダ全体のバイト数
    header_len: usize,
}

/// Zstandard データの復号器。
///
/// 内部のスクラッチバッファを使い回すため、繰り返し復号する場合は
/// 同じ復号器を使うとよい。フレーム内の状態 (Huffman テーブルや
/// FSE テーブル、リピートオフセット) はフレーム境界でリセットされる
/// (フレームは互いに独立であるため)。
///
/// ウィンドウサイズの上限は [`Decoder::set_max_window_size`] で絞れる。
/// 悪意のある入力が過大なメモリを要求することを防ぐために使う。
#[derive(Debug)]
pub struct Decoder {
    /// 1 ブロック分の展開結果を一時的に受けるバッファ
    /// (ブロックの展開サイズは Block_Maximum_Size = 最大 128 KB に収まる)
    /// リテラル用スクラッチバッファ (ブロックごとに再利用)
    literals: Vec<u8>,
    /// 許容するウィンドウサイズの上限
    max_window_size: u64,
    /// 現在処理中のフレームのウィンドウサイズ (フレーム開始時に設定)
    window_size: u64,
    /// Treeless モードで再利用する Huffman テーブル (フレームごとにリセット)
    huffman_table: Option<HuffmanTable>,
    /// Repeat モードで再利用する FSE テーブル (nb_sequences > 0 のブロック更新)
    prev_literals_length_table: Option<FseTable>,
    prev_offset_table: Option<FseTable>,
    prev_match_length_table: Option<FseTable>,
    /// 直近使用オフセット (Repeated_Offset1 / 2 / 3)
    repeat_offsets: [u64; 3],
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// 容量が確保済みの `output` の末尾へバイト列をコピーする。
///
/// 呼び出し側は `output.capacity() - output.len() >= src.len()` を
/// 保証しなければならない。ブロックサイズ上限分を先に確保するため、
/// 復号中は再確保が起きない。
#[inline]
fn append_slice_reserved(output: &mut Vec<u8>, src: &[u8]) {
    debug_assert!(output.len() + src.len() <= output.capacity());
    output.extend_from_slice(src);
}

impl Decoder {
    /// 復号器を作る。
    pub fn new() -> Self {
        Self {
            literals: Vec::new(),
            max_window_size: MAX_WINDOW_SIZE,
            window_size: 0,
            huffman_table: None,
            prev_literals_length_table: None,
            prev_offset_table: None,
            prev_match_length_table: None,
            repeat_offsets: [1, 4, 8],
        }
    }

    /// 許容するウィンドウサイズの上限を設定する。
    ///
    /// これより大きなウィンドウサイズを要求するフレームは
    /// [`Error::WindowTooLarge`] で拒否される。設定値が内部実装の上限を
    /// 超える場合は、内部実装の上限を適用する。
    pub fn set_max_window_size(&mut self, max_window_size: u64) {
        self.max_window_size = max_window_size;
    }

    /// 0 個以上の完全な Zstandard フレームを展開して `output` の末尾へ追記する。
    ///
    /// 複数のフレームがある場合は展開結果を順に連結する (RFC 8878 Section 3.1)。
    /// skippable フレームは読み飛ばす (RFC 8878 Section 3.1.2)。
    ///
    /// `max_output_size` は追記するバイト数の合計の上限である。入力が壊れていたり
    /// 悪意のあるものだったりしても、`output` が呼び出し前の長さから
    /// `max_output_size` バイトを超えて伸びることはない (ブロック単位で
    /// 展開結果を確かめてから追記するため)。展開中に使うメモリは、これとは別に
    /// ウィンドウサイズの上限、128 KB 以下のブロックとリテラルの作業領域、
    /// および `output` の容量 (4 MiB 単位で予約することがある) である。
    ///
    /// エラーを返した場合、`output` は呼び出し前の内容に戻る。
    pub fn decompress(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        max_output_size: usize,
    ) -> Result<(), Error> {
        self.decompress_using_dictionary(input, output, max_output_size, None)
    }

    /// [`Self::decompress`] と同じだが、辞書を使って展開する。
    ///
    /// 連続するフレームはすべて同じ辞書を使う。各フレームの開始時に
    /// 辞書のエントロピー表とリピートオフセットへ戻す
    /// (フレームは互いに独立であるため)。
    /// Dictionary_ID が 0 以外のフレームは、辞書の ID と一致しなければならない
    /// (v1.6.0 の `ZSTD_decompressFrame` と同じ判定)。
    /// ID が 0、またはフィールド自体が無いフレームは、辞書があってもなくても
    /// 復号できる。
    pub fn decompress_using_dictionary(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        max_output_size: usize,
        dictionary: Option<&Dictionary>,
    ) -> Result<(), Error> {
        let start = output.len();
        let result = self.decompress_frames(input, output, start, max_output_size, dictionary);
        if result.is_err() {
            // 途中まで追記した分を捨て、呼び出し前の内容に戻す
            output.truncate(start);
        }
        result
    }

    /// 連続するフレームを順に展開して `output` へ追記する。
    ///
    /// `start` は呼び出し前の `output` の長さであり、追記したバイト数の
    /// 上限検証に使う。エラー時に `output` を元へ戻すのは呼び出し側の責務である。
    fn decompress_frames(
        &mut self,
        mut input: &[u8],
        output: &mut Vec<u8>,
        start: usize,
        max_output_size: usize,
        dictionary: Option<&Dictionary>,
    ) -> Result<(), Error> {
        while !input.is_empty() {
            let consumed =
                self.decode_one_frame(output, input, start, max_output_size, dictionary)?;
            input = &input[consumed..];
        }
        Ok(())
    }

    /// 入力先頭から 1 フレーム (または skippable フレーム) を復号する。
    /// 消費したバイト数を返す。
    fn decode_one_frame(
        &mut self,
        output: &mut Vec<u8>,
        input: &[u8],
        start: usize,
        max_output_size: usize,
        dictionary: Option<&Dictionary>,
    ) -> Result<usize, Error> {
        if input.len() < 4 {
            return Err(Error::UnexpectedEof);
        }
        let magic = u32::from_le_bytes(input[0..4].try_into().expect("input has at least 4 bytes"));
        if (SKIPPABLE_MAGIC_MIN..=SKIPPABLE_MAGIC_MAX).contains(&magic) {
            return skip_frame(input);
        }
        if magic != FRAME_MAGIC {
            return Err(Error::BadMagicNumber);
        }
        // マッチの参照範囲とチェックサムの計算範囲はフレームごとに独立なので
        // フレームの開始位置を別に管理する
        let frame_start = output.len();
        let consumed = self.decode_frame(
            &input[4..],
            output,
            frame_start,
            start,
            max_output_size,
            dictionary,
        )?;
        // マジックナンバー分も消費バイト数に含める
        Ok(4 + consumed)
    }

    /// Zstandard フレーム 1 つを復号する。`input` はマジックナンバーの後ろから。
    /// 消費したバイト数を返す。
    ///
    /// `frame_start` はこのフレームの出力開始位置で、チェックサムの計算範囲と
    /// マッチの参照範囲 (フレーム内の既復号データ) を特定するために使う。
    /// `start` は `decompress` 呼び出し時の `output` の長さで、
    /// 追記バイト数の上限検証に使う。
    fn decode_frame(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        frame_start: usize,
        start: usize,
        max_output_size: usize,
        dictionary: Option<&Dictionary>,
    ) -> Result<usize, Error> {
        let header = parse_frame_header(input, self.max_window_size)?;
        // Dictionary_ID が 0 以外なら、渡された辞書の ID と一致させる
        // (v1.6.0 lib/decompress/zstd_decompress.c の dictionary_wrong 判定)。
        // 0 は「辞書の要否も ID も未指定」なので、辞書があってもエラーにしない
        let frame_dictionary_id = header.dictionary_id.unwrap_or(0);
        if frame_dictionary_id != 0
            && dictionary.is_none_or(|dict| dict.id() != frame_dictionary_id)
        {
            return Err(Error::DictionaryMismatch);
        }
        // 宣言された展開サイズが上限を超えているなら復号前に拒否する
        if header
            .content_size
            .is_some_and(|size| size > max_output_size as u64)
        {
            return Err(Error::OutputTooLarge);
        }

        // フレーム内の状態を初期化する
        // (Huffman テーブルと FSE テーブルはフレーム内の直前のブロックから
        //  引き継ぐ。フレームは互いに独立なので、フレーム開始時に初期化する)
        self.window_size = header.window_size;
        // フレーム開始時の表とリピートオフセットは辞書から取る。
        // 辞書が無ければ RFC 8878 Section 3.1.1.5 の既定値 {1, 4, 8}
        if let Some(dictionary) = dictionary {
            self.huffman_table = dictionary.huffman_table().cloned();
            self.prev_literals_length_table = dictionary.literals_length_table().cloned();
            self.prev_offset_table = dictionary.offset_table().cloned();
            self.prev_match_length_table = dictionary.match_length_table().cloned();
            self.repeat_offsets = dictionary.repeat_offsets();
        } else {
            self.huffman_table = None;
            self.prev_literals_length_table = None;
            self.prev_offset_table = None;
            self.prev_match_length_table = None;
            self.repeat_offsets = [1, 4, 8];
        }

        let mut cursor = header.header_len;
        let mut decoded_size: u64 = 0;
        let block_max = block_maximum_size(&header);
        loop {
            if input.len() < cursor + 3 {
                return Err(Error::UnexpectedEof);
            }
            let header_bytes: [u8; 3] = input[cursor..cursor + 3]
                .try_into()
                .expect("3-byte read must succeed");
            cursor += 3;
            let block_header = u32::from(header_bytes[0])
                | u32::from(header_bytes[1]) << 8
                | u32::from(header_bytes[2]) << 16;
            let is_last = block_header & 1 == 1;
            let block_type = BlockType::from_value((block_header >> 1) & 3)?;
            let block_size = (block_header >> 3) as usize;
            if block_size > block_max {
                // 圧縮サイズ・展開サイズ双方に Block_Maximum_Size が課される
                // (RFC 8878 Section 3.1.1.2.4)
                return Err(Error::BadBlockHeader);
            }

            // ブロックは output へ直接展開する。上限とブロックサイズは
            // バイトを追記する前に確かめる。
            let block_start = output.len();
            // ブロックの最大展開サイズはプロトコル上の定数なので、
            // 入力由来のサイズを信頼せずに一定量ずつ確保する。
            // reserve_exact で倍々成長を避け、ピークメモリを抑える。
            // ブロックサイズが 0 のフレーム (空の内容など) では確保しない。
            if block_max > 0 && output.capacity() - output.len() < block_max {
                output.reserve_exact(OUTPUT_RESERVE_CHUNK.max(block_max));
            }
            match block_type {
                BlockType::Raw => {
                    if input.len() < cursor + block_size {
                        return Err(Error::UnexpectedEof);
                    }
                    if output.len() - start + block_size > max_output_size {
                        return Err(Error::OutputTooLarge);
                    }
                    output.extend_from_slice(&input[cursor..cursor + block_size]);
                    cursor += block_size;
                }
                BlockType::Rle => {
                    if input.len() < cursor + 1 {
                        return Err(Error::UnexpectedEof);
                    }
                    let byte = input[cursor];
                    cursor += 1;
                    if output.len() - start + block_size > max_output_size {
                        return Err(Error::OutputTooLarge);
                    }
                    // ブロックサイズ分を同じバイトで一括して埋める
                    // (容量はブロック開始時に block_max 分が確保済みである)
                    output.resize(output.len() + block_size, byte);
                }
                BlockType::Compressed => {
                    if input.len() < cursor + block_size {
                        return Err(Error::UnexpectedEof);
                    }
                    let block = &input[cursor..cursor + block_size];
                    cursor += block_size;
                    let decoded_before = decoded_size;
                    self.decode_compressed_block(
                        block,
                        decoded_before,
                        frame_start,
                        block_start,
                        start,
                        max_output_size,
                        block_max,
                        output,
                        dictionary,
                    )?;
                }
            }
            let block_decoded = output.len() - block_start;
            if block_decoded > block_max {
                return Err(Error::BadBlockHeader);
            }
            decoded_size += block_decoded as u64;
            if is_last {
                break;
            }
        }

        // チェックサム検証 (RFC 8878 Section 3.1.1)
        if header.has_checksum {
            if input.len() < cursor + 4 {
                return Err(Error::UnexpectedEof);
            }
            let expected = u32::from_le_bytes(
                input[cursor..cursor + 4]
                    .try_into()
                    .expect("4-byte read must succeed"),
            );
            cursor += 4;
            let hash = xxhash::xxh64(&output[frame_start..]);
            if (hash as u32) != expected {
                return Err(Error::ChecksumMismatch);
            }
        }

        // Frame_Content_Size との一致検証
        if header
            .content_size
            .is_some_and(|expected| decoded_size != expected)
        {
            return Err(Error::FrameContentSizeMismatch);
        }

        Ok(cursor)
    }
}

/// skippable フレームを読み飛ばす (RFC 8878 Section 3.1.2)。
fn skip_frame(input: &[u8]) -> Result<usize, Error> {
    if input.len() < 8 {
        return Err(Error::UnexpectedEof);
    }
    let size = u32::from_le_bytes(input[4..8].try_into().expect("input has at least 8 bytes"));
    // マジックナンバー + サイズ + ユーザデータ。Frame_Size は u32 なので
    // u64 で加算し、32 ビット環境でも折り返さないようにする。
    let total = 8u64 + u64::from(size);
    if (input.len() as u64) < total {
        return Err(Error::UnexpectedEof);
    }
    Ok(total as usize)
}

/// 圧縮データ全体 (1 以上のフレームの連結) を一括で復号する。
///
/// 入力は完全なフレーム列でなければならない。末尾に解釈できない
/// データが残っていた場合は、その先頭がマジックナンバーでないため
/// [`Error::BadMagicNumber`] か [`Error::UnexpectedEof`] を返す。
/// 入力が空の場合は [`Error::EmptyInput`] を返す。
///
/// メモリ使用量を厳密に管理したい場合は [`Decoder::decompress`] を使うこと。
///
/// # Examples
///
/// ```
/// use shiguredo_zstd::decoder;
///
/// let compressed: &[u8] = &[
///     0x28, 0xB5, 0x2F, 0xFD, 0x24, 0x05, 0x29, 0x00, 0x00, 0x68, 0x65, 0x6C,
///     0x6C, 0x6F, 0xA3, 0x6D, 0x9F, 0x88,
/// ];
/// let decoded = decoder::decode(compressed).expect("復号できる");
/// assert_eq!(decoded, b"hello");
/// ```
pub fn decode(input: &[u8]) -> Result<Vec<u8>, Error> {
    if input.is_empty() {
        return Err(Error::EmptyInput);
    }
    let mut decoder = Decoder::new();
    let mut output = Vec::new();
    decoder.decompress(input, &mut output, usize::MAX)?;
    Ok(output)
}

/// 辞書を使って圧縮データ全体を一括で復号する。
///
/// `dictionary` は生の内容辞書でも、`zstd --train` の整形済み辞書でもよい。
/// 空の入力は [`decode`] と同じくエラーになる。
///
/// # Examples
///
/// ```
/// use shiguredo_zstd::{decoder, encoder};
///
/// let dictionary = b"hello dictionary content";
/// let compressed =
///     encoder::encode_using_dictionary(b"hello dictionary content!!", dictionary)
///         .expect("圧縮できる");
/// let decoded = decoder::decode_using_dictionary(&compressed, dictionary).expect("復号できる");
/// assert_eq!(decoded, b"hello dictionary content!!");
/// ```
pub fn decode_using_dictionary(input: &[u8], dictionary: &[u8]) -> Result<Vec<u8>, Error> {
    if input.is_empty() {
        return Err(Error::EmptyInput);
    }
    let dictionary = Dictionary::parse(dictionary)?;
    let mut decoder = Decoder::new();
    let mut output = Vec::new();
    decoder.decompress_using_dictionary(input, &mut output, usize::MAX, Some(&dictionary))?;
    Ok(output)
}

/// ブロック開始時点で参照できる辞書の内容を返す。
///
/// v1.6.0 の `ZSTD_checkContinuity` は、そのフレームで既に
/// `Window_Size` 以上を展開し終えたあとで外部辞書を窓から外す。
/// ブロックの途中では可視範囲を変えない。展開量が 0 の最初のブロックでは
/// 辞書全体が有効である。
///
/// RFC 8878 Section 5 は各マッチ時点の展開量が `Window_Size` 以下なら辞書を
/// 参照できるとするため、ちょうど `Window_Size` のときの可否が仕様と異なる。
/// ここでは v1.6.0 の逐次復号の境界に合わせている。
fn visible_dictionary_content(
    dictionary: Option<&Dictionary>,
    produced: u64,
    window_size: u64,
) -> &[u8] {
    let Some(dictionary) = dictionary else {
        return &[];
    };
    if produced > 0 && produced >= window_size {
        &[]
    } else {
        dictionary.content()
    }
}

/// Block_Maximum_Size を計算する (RFC 8878 Section 3.1.1.2.4)。
///
/// Window_Size と 128 KB の小さい方。single segment フレームでは
/// Window_Size = Frame_Content_Size である。
fn block_maximum_size(header: &FrameHeader) -> usize {
    usize::try_from(header.window_size.min(u64::from(BLOCK_MAX_SIZE as u32)))
        .expect("Block_Maximum_Size fits in usize")
}

/// フレームヘッダをパースする (RFC 8878 Section 3.1.1.1)。
///
/// `max_window_size` は呼び出し側が許容するウィンドウサイズの上限で、
/// これを超えるフレームは [`Error::WindowTooLarge`] で拒否する。
fn parse_frame_header(input: &[u8], max_window_size: u64) -> Result<FrameHeader, Error> {
    if input.is_empty() {
        return Err(Error::UnexpectedEof);
    }
    let descriptor = input[0];
    let fcs_flag = descriptor >> 6;
    let single_segment = (descriptor >> 5) & 1 == 1;
    // bit 4 は未使用 (解釈しない)
    // bit 3 は予約ビット: 0 でなければならない (RFC 8878 Section 3.1.1.1.1.4)
    if (descriptor >> 3) & 1 == 1 {
        return Err(Error::BadFrameHeader);
    }
    let has_checksum = (descriptor >> 2) & 1 == 1;
    let did_flag = usize::from(descriptor & 3);
    let did_field_size: usize = [0, 1, 2, 4][did_flag];

    let fcs_field_size: usize = match fcs_flag {
        0 => {
            if single_segment {
                1
            } else {
                0
            }
        }
        1 => 2,
        2 => 4,
        _ => 8,
    };

    let window_descriptor_len = usize::from(!single_segment);
    let header_len = 1 + window_descriptor_len + did_field_size + fcs_field_size;
    if input.len() < header_len {
        return Err(Error::UnexpectedEof);
    }

    // ウィンドウサイズ
    let mut window_size;
    let mut cursor = 1;
    if single_segment {
        // Window_Descriptor は存在せず Window_Size = Frame_Content_Size
        // (RFC 8878 Section 3.1.1.1.1.2)
        window_size = 0;
    } else {
        let window_descriptor = input[cursor];
        cursor += 1;
        let exponent = u32::from(window_descriptor >> 3);
        let mantissa = u32::from(window_descriptor & 7);
        let window_log = 10 + exponent;
        if window_log > 31 {
            return Err(Error::WindowTooLarge);
        }
        let window_base = 1u64 << window_log;
        let window_add = (window_base / 8) * u64::from(mantissa);
        window_size = window_base + window_add;
    }

    // Dictionary_ID (リトルエンディアン)
    let dictionary_id = if did_field_size == 0 {
        None
    } else {
        let mut value: u32 = 0;
        for i in 0..did_field_size {
            value |= u32::from(input[cursor + i]) << (8 * i);
        }
        cursor += did_field_size;
        Some(value)
    };

    // Frame_Content_Size (リトルエンディアン。2 バイト表現のみ +256 の補正)。
    // Single_Segment のときだけ Window_Size になる。それ以外では窓は
    // Window_Descriptor のままで、内容サイズで上書きしない
    // (RFC 8878 Section 3.1.1.1.1.2 / 3.1.1.1.4)
    let content_size = match fcs_field_size {
        0 => None,
        1 => {
            let value = u64::from(input[cursor]);
            cursor += 1;
            Some(value)
        }
        2 => {
            let value = u64::from(u16::from_le_bytes(
                input[cursor..cursor + 2]
                    .try_into()
                    .expect("2-byte read must succeed"),
            )) + 256;
            cursor += 2;
            Some(value)
        }
        4 => {
            let value = u64::from(u32::from_le_bytes(
                input[cursor..cursor + 4]
                    .try_into()
                    .expect("4-byte read must succeed"),
            ));
            cursor += 4;
            Some(value)
        }
        _ => {
            let value = u64::from_le_bytes(
                input[cursor..cursor + 8]
                    .try_into()
                    .expect("8-byte read must succeed"),
            );
            cursor += 8;
            Some(value)
        }
    };
    if single_segment {
        window_size = content_size.expect("single segment frames always have Frame_Content_Size");
    }
    // 内部実装の上限と、呼び出し側が設定した上限の両方で絞る。
    // Single_Segment の窓は内容サイズなので、ここで初めて判定できる
    if window_size > MAX_WINDOW_SIZE || window_size > max_window_size {
        return Err(Error::WindowTooLarge);
    }
    // 順に読み進めた cursor と事前計算したヘッダ長が一致することを確認する
    debug_assert_eq!(cursor, header_len);

    Ok(FrameHeader {
        window_size,
        dictionary_id,
        content_size,
        has_checksum,
        header_len,
    })
}

impl Decoder {
    /// 圧縮ブロックを復号して `output` へ直接書き込む。
    ///
    /// マッチの参照先は次の 3 つである。
    ///
    /// - `output` の `frame_start` 以降 (このブロックより前の既復号データ)
    /// - このブロック内で既に展開したデータ
    /// - 辞書の内容 (このブロックの開始時点でまだ窓の中にある場合)
    ///
    /// 参照位置はフレーム先端からの相対位置で決める。それを超える距離は
    /// 辞書の末尾から遡る。
    #[expect(
        clippy::too_many_arguments,
        reason = "ブロック復号の文脈をまとめて渡す"
    )]
    fn decode_compressed_block(
        &mut self,
        block: &[u8],
        decoded_before: u64,
        frame_start: usize,
        block_start: usize,
        start: usize,
        max_output_size: usize,
        block_max: usize,
        output: &mut Vec<u8>,
        dictionary: Option<&Dictionary>,
    ) -> Result<(), Error> {
        // リテラルセクション (RFC 8878 Section 3.1.1.3.1)
        let literals_section_size = self.decode_literals(block, block_max)?;
        let literals = core::mem::take(&mut self.literals);
        // 可視範囲はこのブロックの開始時点で固定する
        // (v1.6.0 はブロックの途中で辞書を窓から外さない)
        let dictionary_content =
            visible_dictionary_content(dictionary, decoded_before, self.window_size);
        let result = self.decode_sequences(
            &block[literals_section_size..],
            &literals,
            output,
            frame_start,
            block_start,
            start,
            max_output_size,
            block_max,
            dictionary_content,
        );
        self.literals = literals;
        result
    }

    /// リテラルセクションを復号して `self.literals` に格納する。
    /// リテラルセクション全体のバイト数を返す。
    fn decode_literals(&mut self, block: &[u8], block_max: usize) -> Result<usize, Error> {
        if block.is_empty() {
            return Err(Error::UnexpectedEof);
        }
        let first = block[0];
        let block_type = LiteralsBlockType::from_value(u32::from(first & 3))?;
        let size_format = (first >> 2) & 3;

        self.literals.clear();
        match block_type {
            LiteralsBlockType::Raw | LiteralsBlockType::Rle => {
                // Size_Format は 1-2 ビット (RFC 8878 Section 3.1.1.3.1.1)
                let (regenerated_size, header_len) = match size_format {
                    0 | 2 => {
                        // 1 バイト形式: 下位 5 ビット
                        (usize::from(first >> 3), 1)
                    }
                    1 => {
                        if block.len() < 2 {
                            return Err(Error::UnexpectedEof);
                        }
                        (usize::from(first >> 4) + (usize::from(block[1]) << 4), 2)
                    }
                    _ => {
                        if block.len() < 3 {
                            return Err(Error::UnexpectedEof);
                        }
                        (
                            usize::from(first >> 4)
                                + (usize::from(block[1]) << 4)
                                + (usize::from(block[2]) << 12),
                            3,
                        )
                    }
                };
                if regenerated_size > block_max {
                    return Err(Error::BadLiteralsSection);
                }
                match block_type {
                    LiteralsBlockType::Raw => {
                        if block.len() < header_len + regenerated_size {
                            return Err(Error::UnexpectedEof);
                        }
                        self.literals
                            .extend_from_slice(&block[header_len..header_len + regenerated_size]);
                        // Raw のセクション内容は Regenerated_Size バイト
                        Ok(header_len + regenerated_size)
                    }
                    LiteralsBlockType::Rle => {
                        if block.len() < header_len + 1 {
                            return Err(Error::UnexpectedEof);
                        }
                        let byte = block[header_len];
                        // RLE リテラルは同じバイトの繰り返しなので一括で埋める
                        self.literals
                            .resize(self.literals.len() + regenerated_size, byte);
                        // RLE のセクション内容は 1 バイト
                        // (RFC 8878 Section 3.1.1.3.1.3)
                        Ok(header_len + 1)
                    }
                    _ => unreachable!("block_type is Raw or Rle"),
                }
            }
            LiteralsBlockType::Compressed | LiteralsBlockType::Treeless => {
                // Size_Format は常に 2 ビット (RFC 8878 Section 3.1.1.3.1.1)
                let (size_bits, header_len, four_streams): (u32, usize, bool) = match size_format {
                    0 => (10, 3, false),
                    1 => (10, 3, true),
                    2 => (14, 4, true),
                    _ => (18, 5, true),
                };
                if block.len() < header_len {
                    return Err(Error::UnexpectedEof);
                }
                let regenerated_size = raw_field(block, 4, size_bits);
                let compressed_size = raw_field(block, 4 + size_bits as usize, size_bits);
                if regenerated_size > block_max {
                    return Err(Error::BadLiteralsSection);
                }
                // 4 ストリーム形式は 6 リテラル未満では使えない
                // (RFC 8878 Section 3.1.1.3.1.6、Errata 7297)
                if four_streams && regenerated_size < MIN_LITERALS_FOR_4_STREAMS {
                    return Err(Error::BadLiteralsSection);
                }
                if block.len() < header_len + compressed_size {
                    return Err(Error::UnexpectedEof);
                }
                let region = &block[header_len..header_len + compressed_size];

                // Huffman テーブルの取得 (Compressed は新規、Treeless は再利用)
                let (table, streams): (HuffmanTable, &[u8]) = match block_type {
                    LiteralsBlockType::Compressed => {
                        let parsed = huffman::parse_tree_description(region)?;
                        let table = parsed.table;
                        // 次ブロック以降の Treeless モード用に保持する
                        self.huffman_table = Some(table.clone());
                        let streams = &region[parsed.consumed_bytes..];
                        (table, streams)
                    }
                    LiteralsBlockType::Treeless => {
                        let table = self
                            .huffman_table
                            .clone()
                            .ok_or(Error::BadLiteralsSection)?;
                        (table, region)
                    }
                    _ => unreachable!("block_type is Compressed or Treeless"),
                };

                // 1 ストリームまたは 4 ストリームの復号
                // (RFC 8878 Section 3.1.1.3.1.6)
                if four_streams {
                    // ジャンプテーブルは Huffman テーブル記述の後ろ
                    // (ストリーム領域の先頭) に置かれる
                    if streams.len() < 6 {
                        return Err(Error::BadLiteralsSection);
                    }
                    let stream1 = usize::from(u16::from_le_bytes(
                        streams[0..2].try_into().expect("2-byte read must succeed"),
                    ));
                    let stream2 = usize::from(u16::from_le_bytes(
                        streams[2..4].try_into().expect("2-byte read must succeed"),
                    ));
                    let stream3 = usize::from(u16::from_le_bytes(
                        streams[4..6].try_into().expect("2-byte read must succeed"),
                    ));
                    let total = streams.len() - 6;
                    if stream1 + stream2 + stream3 > total {
                        return Err(Error::BadLiteralsSection);
                    }
                    let stream4 = total - stream1 - stream2 - stream3;
                    // 各ストリームの展開サイズ
                    // 先頭 3 ストリームは (Regenerated_Size+3)/4、
                    // 最終ストリームが残りを担う (RFC 8878 Section 3.1.1.3.1.6)
                    let chunk = regenerated_size.div_ceil(4);
                    if chunk * 3 > regenerated_size {
                        return Err(Error::BadLiteralsSection);
                    }
                    let last_chunk = regenerated_size - chunk * 3;
                    let mut cursor = 6;
                    let stream1_bytes = &streams[cursor..cursor + stream1];
                    cursor += stream1;
                    let stream2_bytes = &streams[cursor..cursor + stream2];
                    cursor += stream2;
                    let stream3_bytes = &streams[cursor..cursor + stream3];
                    cursor += stream3;
                    let stream4_bytes = &streams[cursor..cursor + stream4];
                    let reader1 = BackwardBitReader::new(stream1_bytes)?;
                    let reader2 = BackwardBitReader::new(stream2_bytes)?;
                    let reader3 = BackwardBitReader::new(stream3_bytes)?;
                    let reader4 = BackwardBitReader::new(stream4_bytes)?;
                    // 4 ストリームの出力先を確保する。全バイトを復号して
                    // 書き込むため、既存の内容は問題にならない。末尾の 4 バイトは
                    // ストリームごとの 4 バイト書き込み用の余白である。
                    self.literals.resize(regenerated_size + 4, 0);
                    let counts = [chunk, chunk, chunk, last_chunk];
                    let bases = [0usize, chunk, 2 * chunk, 3 * chunk];
                    let mut readers = [reader1, reader2, reader3, reader4];
                    let mut positions = [0usize; 4];
                    loop {
                        let mut progressed = false;
                        for stream in 0..4 {
                            let remaining = counts[stream] - positions[stream];
                            if remaining == 0 {
                                continue;
                            }
                            progressed = true;
                            let start = bases[stream] + positions[stream];
                            let written = table.decode_up_to_four(
                                &mut readers[stream],
                                &mut self.literals[start..start + 4],
                                remaining,
                            );
                            positions[stream] += written;
                        }
                        if !progressed {
                            break;
                        }
                    }
                    for reader in &readers {
                        if !reader.fully_consumed() || reader.overflowed() {
                            return Err(Error::IncompleteBitstream);
                        }
                    }
                    self.literals.truncate(regenerated_size);
                } else {
                    let mut reader = BackwardBitReader::new(streams)?;
                    table.decode_stream(&mut reader, regenerated_size, &mut self.literals)?;
                }
                Ok(header_len + compressed_size)
            }
        }
    }

    /// シーケンスセクションを復号して出力に反映する
    /// (RFC 8878 Section 3.1.1.3.2 / 3.1.1.4)。
    #[expect(
        clippy::too_many_arguments,
        reason = "シーケンス復号の文脈をまとめて渡す"
    )]
    fn decode_sequences(
        &mut self,
        section: &[u8],
        literals: &[u8],
        output: &mut Vec<u8>,
        frame_start: usize,
        block_start: usize,
        start: usize,
        max_output_size: usize,
        block_max: usize,
        dictionary_content: &[u8],
    ) -> Result<(), Error> {
        if section.is_empty() {
            return Err(Error::UnexpectedEof);
        }
        // Number_of_Sequences (1-3 バイトの可変長)
        let byte0 = section[0];
        let (nb_sequences, header_len) = if byte0 == 0 {
            // シーケンス無し: リテラルがそのまま出力になる。
            // FSE テーブルは更新しない (RFC 8878 Section 3.1.1.3.2.1)
            if section.len() != 1 {
                return Err(Error::BadSequencesSection);
            }
            if output.len() - start + literals.len() > max_output_size {
                return Err(Error::OutputTooLarge);
            }
            if output.len() - block_start + literals.len() > block_max {
                return Err(Error::BadBlockHeader);
            }
            append_slice_reserved(output, literals);
            return Ok(());
        } else if byte0 < 128 {
            (usize::from(byte0), 1)
        } else if byte0 < 255 {
            if section.len() < 2 {
                return Err(Error::UnexpectedEof);
            }
            ((usize::from(byte0 - 128) << 8) + usize::from(section[1]), 2)
        } else {
            if section.len() < 3 {
                return Err(Error::UnexpectedEof);
            }
            (
                usize::from(section[1]) + (usize::from(section[2]) << 8) + 0x7F00,
                3,
            )
        };

        // Symbol_Compression_Modes
        if section.len() < header_len + 1 {
            return Err(Error::UnexpectedEof);
        }
        let modes_byte = section[header_len];
        // 予約ビットは 0 でなければならない (RFC 8878 Section 3.1.1.3.2.1)
        if modes_byte & 3 != 0 {
            return Err(Error::BadSequencesSection);
        }
        let ll_mode = SequenceCompressionMode::from_value(u32::from((modes_byte >> 6) & 3))?;
        let of_mode = SequenceCompressionMode::from_value(u32::from((modes_byte >> 4) & 3))?;
        let ml_mode = SequenceCompressionMode::from_value(u32::from((modes_byte >> 2) & 3))?;

        // テーブルは LL → OF → ML の順で並ぶ (RFC 8878 Section 3.1.1.3.2)
        let mut cursor = header_len + 1;
        let ll_table = self.build_sequence_table(
            ll_mode,
            &mut cursor,
            section,
            &LITERALS_LENGTH_TABLE_SPEC,
            self.prev_literals_length_table.as_ref(),
        )?;
        let of_table = self.build_sequence_table(
            of_mode,
            &mut cursor,
            section,
            &OFFSET_TABLE_SPEC,
            self.prev_offset_table.as_ref(),
        )?;
        let ml_table = self.build_sequence_table(
            ml_mode,
            &mut cursor,
            section,
            &MATCH_LENGTH_TABLE_SPEC,
            self.prev_match_length_table.as_ref(),
        )?;

        // 後続のビットストリームを復号する
        let bitstream = &section[cursor..];
        let mut reader = BackwardBitReader::new(bitstream)?;

        // 初期 state は LL → OF → ML の順で読む
        // (RFC 8878 Section 3.1.1.3.2.1.2)
        let mut ll_state = reader.read_bits(u32::from(ll_table.accuracy_log)) as usize;
        let mut of_state = reader.read_bits(u32::from(of_table.accuracy_log)) as usize;
        let mut ml_state = reader.read_bits(u32::from(ml_table.accuracy_log)) as usize;
        if ll_state >= ll_table.entries.len()
            || of_state >= of_table.entries.len()
            || ml_state >= ml_table.entries.len()
        {
            return Err(Error::BadSequencesSection);
        }

        // シーケンス実行。リテラル消費位置を管理する。
        // 追記上限は max_output_size とブロック上限の厳しい方で、
        // 通常経路の比較を 1 回にするため先に合成しておく。
        let append_limit = start
            .saturating_add(max_output_size)
            .min(block_start.saturating_add(block_max));
        let mut literals_cursor = 0usize;
        for index in 0..nb_sequences {
            let is_last = index + 1 == nb_sequences;
            // 状態の更新で同じエントリを引き直さないよう、先に読み出す
            let ll_entry = ll_table.entry_unchecked(ll_state);
            let of_entry = of_table.entry_unchecked(of_state);
            let ml_entry = ml_table.entry_unchecked(ml_state);
            let ll_code = ll_entry.symbol;
            let of_code = of_entry.symbol;
            let ml_code = ml_entry.symbol;
            if usize::from(ll_code) > MAX_LITERALS_LENGTH_CODE
                || usize::from(of_code) > MAX_OFFSET_CODE
                || usize::from(ml_code) > MAX_MATCH_LENGTH_CODE
            {
                return Err(Error::BadSequencesSection);
            }

            // 追加ビットは offset → ML → LL の順で読む
            // (RFC 8878 Section 3.1.1.3.2.1.2)
            let of_code_u = usize::from(of_code);
            let ml_code_u = usize::from(ml_code);
            let ll_code_u = usize::from(ll_code);
            let of_extra_nb = u32::from(of_code);
            let ml_extra_nb = u32::from(MATCH_LENGTH_EXTRA_BITS[ml_code_u]);
            let ll_extra_nb = u32::from(LITERALS_LENGTH_EXTRA_BITS[ll_code_u]);
            let total_extra_nb = of_extra_nb + ml_extra_nb + ll_extra_nb;
            // 最大値は 31 + 16 + 16 で 64 未満になる
            debug_assert!(total_extra_nb <= 64, "extra bits must fit in a read");
            // state 更新ビットは追加ビットの直後に続く。両方を 1 回の
            // 先読みに収められる場合は、まとめて取り出して 1 回で消費する。
            let ll_state_nb = if is_last {
                0
            } else {
                u32::from(ll_entry.nb_bits)
            };
            let ml_state_nb = if is_last {
                0
            } else {
                u32::from(ml_entry.nb_bits)
            };
            let of_state_nb = if is_last {
                0
            } else {
                u32::from(of_entry.nb_bits)
            };
            let total_state_nb = ll_state_nb + ml_state_nb + of_state_nb;
            let combined_nb = total_extra_nb + total_state_nb;
            let (of_extra, ml_extra, ll_extra, state_bits) = if combined_nb <= 64 {
                let bits = reader.peek_left_aligned(combined_nb);
                let of_extra = if of_extra_nb == 0 {
                    0
                } else {
                    (bits >> (64 - of_extra_nb)) & ((1u64 << of_extra_nb) - 1)
                };
                let ml_extra = if ml_extra_nb == 0 {
                    0
                } else {
                    (bits >> (64 - of_extra_nb - ml_extra_nb)) & ((1u64 << ml_extra_nb) - 1)
                };
                let ll_extra = if ll_extra_nb == 0 {
                    0
                } else {
                    (bits >> (64 - total_extra_nb)) & ((1u64 << ll_extra_nb) - 1)
                };
                let ll_state_bits = if ll_state_nb == 0 {
                    0
                } else {
                    (bits >> (64 - total_extra_nb - ll_state_nb)) & ((1u64 << ll_state_nb) - 1)
                };
                let ml_state_bits = if ml_state_nb == 0 {
                    0
                } else {
                    (bits >> (64 - total_extra_nb - ll_state_nb - ml_state_nb))
                        & ((1u64 << ml_state_nb) - 1)
                };
                let of_state_bits = if of_state_nb == 0 {
                    0
                } else {
                    (bits >> (64 - combined_nb)) & ((1u64 << of_state_nb) - 1)
                };
                reader.skip_bits(combined_nb);
                (
                    of_extra,
                    ml_extra,
                    ll_extra,
                    Some((ll_state_bits, ml_state_bits, of_state_bits)),
                )
            } else {
                let bits = reader.peek_left_aligned(total_extra_nb);
                let of_extra = if of_extra_nb == 0 {
                    0
                } else {
                    (bits >> (64 - of_extra_nb)) & ((1u64 << of_extra_nb) - 1)
                };
                let ml_extra = if ml_extra_nb == 0 {
                    0
                } else {
                    (bits >> (64 - of_extra_nb - ml_extra_nb)) & ((1u64 << ml_extra_nb) - 1)
                };
                let ll_extra = if ll_extra_nb == 0 {
                    0
                } else {
                    (bits >> (64 - total_extra_nb)) & ((1u64 << ll_extra_nb) - 1)
                };
                reader.skip_bits(total_extra_nb);
                (of_extra, ml_extra, ll_extra, None)
            };
            let offset_value = (1u64 << of_code_u) + of_extra;
            let match_length = MATCH_LENGTH_BASE[ml_code_u] + ml_extra as u32;
            let literals_length = LITERALS_LENGTH_BASE[ll_code_u] + ll_extra as u32;

            // リテラルのコピー
            let literals_length = literals_length as usize;
            if literals_cursor + literals_length > literals.len() {
                return Err(Error::BadSequencesSection);
            }
            let append = literals_length + match_length as usize;
            if append > append_limit - output.len() {
                // どちらの上限に違反したかを調べて返す
                if output.len() - start + append > max_output_size {
                    return Err(Error::OutputTooLarge);
                }
                return Err(Error::BadBlockHeader);
            }
            if literals_length > 0 {
                append_slice_reserved(
                    output,
                    &literals[literals_cursor..literals_cursor + literals_length],
                );
            }
            literals_cursor += literals_length;

            // オフセット解決とリピートオフセット更新 (RFC 8878 Section 3.1.1.5)
            let offset = self.resolve_offset(offset_value, literals_length == 0)?;
            // マッチのコピー (オーバーラップもバイト単位で正しく処理する)。
            // 既に展開した範囲を超える距離は辞書の末尾から遡る
            // (RFC 8878 Section 5)。辞書へ入るマッチは Window_Size を超えてよい。
            // 出力側だけを指すマッチは従来どおり Window_Size 以内に限る
            self.copy_match(
                offset,
                match_length,
                frame_start,
                output,
                dictionary_content,
            )?;

            if !is_last {
                // state 更新は LL → ML → OF の順 (RFC 8878 Section 3.1.1.3.2.1.2)。
                // 追加ビットとまとめて先読みできなかった場合だけ、ここで読む。
                let (ll_bits, ml_bits, of_bits) = if let Some(bits) = state_bits {
                    bits
                } else {
                    // 最大値は 9 + 9 + 8 で 64 未満になる
                    debug_assert!(total_state_nb <= 64, "state bits must fit in a read");
                    let bits = reader.peek_left_aligned(total_state_nb);
                    let ll_bits = if ll_state_nb == 0 {
                        0
                    } else {
                        (bits >> (64 - ll_state_nb)) & ((1u64 << ll_state_nb) - 1)
                    };
                    let ml_bits = if ml_state_nb == 0 {
                        0
                    } else {
                        (bits >> (64 - ll_state_nb - ml_state_nb)) & ((1u64 << ml_state_nb) - 1)
                    };
                    let of_bits = if of_state_nb == 0 {
                        0
                    } else {
                        (bits >> (64 - total_state_nb)) & ((1u64 << of_state_nb) - 1)
                    };
                    reader.skip_bits(total_state_nb);
                    (ll_bits, ml_bits, of_bits)
                };
                ll_state = (ll_entry.baseline + ll_bits as u32) as usize;
                ml_state = (ml_entry.baseline + ml_bits as u32) as usize;
                of_state = (of_entry.baseline + of_bits as u32) as usize;
                if ll_state >= ll_table.entries.len()
                    || ml_state >= ml_table.entries.len()
                    || of_state >= of_table.entries.len()
                {
                    return Err(Error::BadSequencesSection);
                }
            }
        }

        // ビットストリームは正確に消費されなければならない
        // (先頭を超えて読んだ場合も不正)
        if !reader.fully_consumed() || reader.overflowed() {
            return Err(Error::IncompleteBitstream);
        }

        // 残ったリテラルは末尾に追加する (RFC 8878 Section 3.1.1.3.2)
        let remaining = literals.len() - literals_cursor;
        if remaining > append_limit - output.len() {
            if output.len() - start + remaining > max_output_size {
                return Err(Error::OutputTooLarge);
            }
            return Err(Error::BadBlockHeader);
        }
        append_slice_reserved(output, &literals[literals_cursor..]);

        // このブロックで使ったテーブルを次ブロック以降の Repeat モード用に保持する
        self.prev_literals_length_table = Some(ll_table);
        self.prev_offset_table = Some(of_table);
        self.prev_match_length_table = Some(ml_table);

        Ok(())
    }

    /// シーケンス用 FSE テーブルを構築 (または取得) する。
    ///
    /// `cursor` はテーブル記述の読み出し位置で、消費したぶん進める。
    fn build_sequence_table(
        &self,
        mode: SequenceCompressionMode,
        cursor: &mut usize,
        section: &[u8],
        spec: &SequenceTableSpec,
        previous: Option<&FseTable>,
    ) -> Result<FseTable, Error> {
        match mode {
            SequenceCompressionMode::Predefined => {
                fse::predefined_table(spec.default_distribution, spec.default_accuracy_log)
            }
            SequenceCompressionMode::Rle => {
                if *cursor >= section.len() {
                    return Err(Error::UnexpectedEof);
                }
                let symbol = section[*cursor];
                *cursor += 1;
                if usize::from(symbol) > spec.max_code {
                    return Err(Error::BadSequencesSection);
                }
                Ok(FseTable::new_rle(symbol))
            }
            SequenceCompressionMode::FseCompressed => {
                let (normalized, consumed) = fse::parse_normalized_counts(
                    &section[*cursor..],
                    spec.max_code,
                    spec.max_accuracy_log,
                )?;
                *cursor += consumed;
                fse::build_decode_table(&normalized.probabilities, normalized.accuracy_log)
            }
            SequenceCompressionMode::Repeat => previous.cloned().ok_or(Error::BadSequencesSection),
        }
    }

    /// 1 つのマッチを `output` へコピーする。
    ///
    /// `offset` が現在の展開位置より大きければ、差分だけ辞書の末尾から読む。
    /// マッチが辞書と出力の境界をまたぐ場合は、辞書を読み終えた続きを
    /// 出力の先頭から読む (v1.6.0 の `ZSTD_execSequenceEnd` と同じ分岐)。
    #[inline]
    fn copy_match(
        &mut self,
        offset: u64,
        match_length: u32,
        frame_start: usize,
        output: &mut Vec<u8>,
        dictionary_content: &[u8],
    ) -> Result<(), Error> {
        if offset == 0 {
            return Err(Error::BadOffset);
        }
        let frame_pos = output.len() - frame_start;
        let mut length = match_length as usize;
        if offset > frame_pos as u64 {
            // 参照先が辞書側へはみ出す場合は、まず辞書の末尾側をまとめて
            // コピーする。はみ出し量が辞書より大きい場合は不正である
            // (従来の 1 バイトずつの経路でも先頭の 1 バイトで同じ判定になる)。
            let into_dictionary = offset - frame_pos as u64;
            if into_dictionary > dictionary_content.len() as u64 {
                return Err(Error::BadOffset);
            }
            let dict_len = dictionary_content.len();
            let from_dict = (into_dictionary as usize).min(length);
            let dict_start = dict_len - into_dictionary as usize;
            output.extend_from_slice(&dictionary_content[dict_start..dict_start + from_dict]);
            length -= from_dict;
            if length == 0 {
                return Ok(());
            }
            // ここでは offset が現在の展開位置と一致しており、残りは
            // 出力の先頭から読む (v1.6.0 の ZSTD_execSequenceEnd と同じ分岐)
        } else if offset > self.window_size {
            // 出力内を参照しているがウィンドウ外
            return Err(Error::BadOffset);
        }
        // 出力側を参照する経路。参照元が出力内なら辞書の内容は関係しない
        // (RFC 8878 Section 3.1.1.5)。
        let offset_usize = offset as usize;
        if offset_usize == 1 {
            // オーバーラップかつオフセット 1 は末尾バイトの繰り返しである
            let byte = output[output.len() - 1];
            output.resize(output.len() + length, byte);
        } else if offset_usize >= length {
            // 非オーバーラップ
            let source = output.len() - offset_usize;
            // コピー元とコピー先は重ならない
            output.extend_from_within(source..source + length);
        } else {
            // オーバーラップするマッチは offset バイトずつ複製する
            let mut remaining = length;
            while remaining > 0 {
                let chunk = offset_usize.min(remaining);
                let source = output.len() - offset_usize;
                // chunk <= offset なのでコピー元とコピー先は重ならない
                output.extend_from_within(source..source + chunk);
                remaining -= chunk;
            }
        }
        Ok(())
    }

    /// オフセット値から実際のオフセットを解決し、リピートオフセットを更新する
    /// (RFC 8878 Section 3.1.1.5)。
    ///
    /// オフセット値 1-3 はリピートコードを意味する。リテラル長が 0 の場合は
    /// リピートオフセットが 1 つずれる。
    fn resolve_offset(
        &mut self,
        offset_value: u64,
        literals_length_zero: bool,
    ) -> Result<u64, Error> {
        if offset_value > 3 {
            // リピートオフセットを 1 つずらして新オフセットを先頭に置く
            let offset = offset_value - 3;
            self.repeat_offsets[2] = self.repeat_offsets[1];
            self.repeat_offsets[1] = self.repeat_offsets[0];
            self.repeat_offsets[0] = offset;
            return Ok(offset);
        }
        // リピートコード
        if literals_length_zero && offset_value == 3 {
            // Repeated_Offset1 - 1 (値 0 になる場合は不正)
            let offset = self.repeat_offsets[0] - 1;
            if offset == 0 {
                return Err(Error::BadOffset);
            }
            self.repeat_offsets[2] = self.repeat_offsets[1];
            self.repeat_offsets[1] = self.repeat_offsets[0];
            self.repeat_offsets[0] = offset;
            return Ok(offset);
        }
        // 参照先のリピートオフセットを決める
        // (リテラル長 0 の場合は 1 つずらす)
        let index = usize::try_from(offset_value + u64::from(literals_length_zero))
            .expect("offset_value is at most 3")
            - 1;
        let offset = self.repeat_offsets[index];
        // 参照したオフセットを先頭に回す (単一ステップの回転)
        // index 0 (Rep1 参照) は変化なし、index 1 は Rep1 と Rep2 の入替、
        // index 2 は Rep3 を先頭に回す
        if index == 1 {
            self.repeat_offsets[1] = self.repeat_offsets[0];
        } else if index == 2 {
            self.repeat_offsets[2] = self.repeat_offsets[1];
            self.repeat_offsets[1] = self.repeat_offsets[0];
        }
        self.repeat_offsets[0] = offset;
        Ok(offset)
    }
}

/// `bit_offset` ビット目から `bits` ビットのフィールド値を取り出す
/// (リトルエンディアン)。
fn raw_field(bytes: &[u8], bit_offset: usize, bits: u32) -> usize {
    let mut value: usize = 0;
    for i in 0..bits {
        let bit_index = bit_offset + i as usize;
        let byte = bytes[bit_index / 8];
        let bit = (byte >> (bit_index % 8)) & 1;
        value |= usize::from(bit) << i;
    }
    value
}
