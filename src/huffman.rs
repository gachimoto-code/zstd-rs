//! Huffman 符号の復号。
//!
//! リテラルセクションの圧縮に使われる (RFC 8878 Section 4.2)。
//! Section 4.2.1 のテーブル記述 (重み列) をパースして復号テーブルを構築し、
//! Section 4.2.2 の後方読みビットストリームからリテラルを復号する。
//! 注意: RFC 8878 Section 4.2.2 の具体例 (Table 25 / Table 26) は
//! 同一 weight のシンボルへのコード割り当てが相互に矛盾しており、
//! 参照実装 (HUF_readDTableX1 / HUF_buildCTable) の挙動を正とする。

use alloc::{vec, vec::Vec};

use crate::bit_reader::BackwardBitReader;
use crate::error::Error;
use crate::fse;

/// Huffman コード長の上限 (RFC 8878 Section 4.2.1)。
pub const MAX_CODE_LENGTH: u8 = 11;
/// 重みの最大値。
pub const MAX_WEIGHT: u8 = 11;

/// Huffman 復号テーブルの 1 エントリ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HufEntry {
    /// このインデックスに対応するシンボル
    pub symbol: u8,
    /// このシンボルのコード長 (ビット数)
    pub nb_bits: u8,
}

/// Huffman 復号テーブル。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuffmanTable {
    /// コード長の最大値 (テーブルサイズは 2^max_bits)
    max_bits: u8,
    /// テーブル実体 (長さ 2^max_bits)
    entries: Vec<HufEntry>,
}

/// Huffman テーブル記述のパース結果。
pub struct ParsedTree {
    /// 構築した復号テーブル
    pub table: HuffmanTable,
    /// テーブル記述が消費したバイト数 (この後ろにビットストリームが続く)
    pub consumed_bytes: usize,
}

/// Huffman テーブル記述をパースして復号テーブルを構築する。
///
/// `data` はテーブル記述の開始位置から始まるスライス (後続の
/// ビットストリームが含まれていてもよい)。
///
/// (RFC 8878 Section 4.2.1.1: headerByte >= 128 なら 4 ビット直接表現、
/// それ未満なら FSE 圧縮された重み列)
pub fn parse_tree_description(data: &[u8]) -> Result<ParsedTree, Error> {
    if data.is_empty() {
        return Err(Error::BadHuffmanTable);
    }
    let header_byte = data[0];
    let (weights, consumed_bytes): (Vec<u8>, usize);

    if header_byte >= 128 {
        // 直接表現: 1 シンボル 4 ビット。重みは 2 つずつ 1 バイトに詰められる
        // (RFC 8878 Section 4.2.1.1)
        let explicit_count = usize::from(header_byte) - 127;
        let weights_bytes = explicit_count.div_ceil(2);
        if data.len() < 1 + weights_bytes {
            return Err(Error::UnexpectedEof);
        }
        let mut w = Vec::new();
        for i in 0..explicit_count {
            let byte = data[1 + i / 2];
            // 奇数個の場合、末尾バイトの下位ニブルは無視する (C 実装と同じ)
            if i % 2 == 0 {
                w.push(byte >> 4);
            } else {
                w.push(byte & 0xF);
            }
        }
        weights = w;
        consumed_bytes = 1 + weights_bytes;
    } else {
        // FSE 圧縮された重み列 (RFC 8878 Section 4.2.1.2)
        let fse_size = usize::from(header_byte);
        if fse_size == 0 {
            return Err(Error::BadHuffmanTable);
        }
        if data.len() < 1 + fse_size {
            return Err(Error::UnexpectedEof);
        }
        let region = &data[1..1 + fse_size];
        // 重み値のアルファベットは 0..=12 (C 実装 HUF_readStats と同じ上限)、
        // accuracy log の上限は 6 (RFC 8878 Section 4.2.1.2)
        let (normalized, table_bytes) = fse::parse_normalized_counts(region, 12, 6)?;
        if table_bytes >= region.len() {
            // テーブル記述がビットストリーム領域を食い潰した
            return Err(Error::BadHuffmanTable);
        }
        let fse_table =
            fse::build_decode_table(&normalized.probabilities, normalized.accuracy_log)?;
        let mut reader = BackwardBitReader::new(&region[table_bytes..])?;
        // 明示される重みは最大 255 個 (最後の 1 個は推定されるため)
        let w = fse::decode_two_state_symbols(&mut reader, &fse_table, 255)?;
        weights = w;
        consumed_bytes = 1 + fse_size;
    }

    let table = build_table_from_weights(&weights)?;
    Ok(ParsedTree {
        table,
        consumed_bytes,
    })
}

/// 重み列から Huffman 復号テーブルを構築する。
///
/// 最後のシンボルの重みは「合計を 2 の冪に完成させる」ことで決定する
/// (RFC 8878 Section 4.2.1)。
pub fn build_table_from_weights(weights: &[u8]) -> Result<HuffmanTable, Error> {
    if weights.is_empty() {
        return Err(Error::BadHuffmanTable);
    }
    if weights.len() > 256 {
        // シンボルは 256 種類までである (最後の 1 個は推定する)
        return Err(Error::BadHuffmanTable);
    }
    // 重みの値域チェックと合計の計算
    let mut weight_total: u32 = 0;
    let mut rank1_count: u32 = 0;
    for &w in weights {
        if w > MAX_WEIGHT {
            return Err(Error::BadHuffmanTable);
        }
        if w > 0 {
            weight_total += 1u32 << (w - 1);
            if w == 1 {
                rank1_count += 1;
            }
        }
    }
    if weight_total == 0 {
        return Err(Error::BadHuffmanTable);
    }
    // Max_Number_of_Bits = 最上位セットビット位置 + 1 (RFC 8878 Section 4.2.1)
    let max_bits = (31 - weight_total.leading_zeros()) + 1;
    if max_bits > u32::from(MAX_CODE_LENGTH) {
        return Err(Error::BadHuffmanTable);
    }
    let total = 1u32 << max_bits;
    let rest = total - weight_total;
    // 最後のシンボルの重みは 2 の冪で完成することを要求する
    // (RFC 8878 Section 4.2.1: completing to the nearest power of 2)
    if rest == 0 || (rest & (rest - 1)) != 0 {
        return Err(Error::BadHuffmanTable);
    }
    let last_weight = (31 - rest.leading_zeros()) + 1;

    // weight 1 のシンボルは 2 個以上かつ偶数個でなければならない
    // (完全なプレフィックス木の最深部は兄弟ペアで現れる。
    //  参照実装 HUF_readStats も同じ条件で検証する)
    let rank1_total = rank1_count + u32::from(last_weight == 1);
    if rank1_total < 2 || !rank1_total.is_multiple_of(2) {
        return Err(Error::BadHuffmanTable);
    }

    // シンボル総数 (明示 + 推定の 1 個) は 256 以下
    let num_symbols = weights.len() + 1;
    if num_symbols > 256 {
        return Err(Error::BadHuffmanTable);
    }

    // テーブルを埋める: 重み昇順 (同一重み内はシンボル昇順) で、
    // 低い位置 (=値の小さいコード) から順に割り当てる。
    // 最後のシンボル (推定した重み) も同じ重みグループ内の自然順に置く。
    // 参照実装 HUF_readDTableX1 と同じ順序である。
    let mut all_weights = weights.to_vec();
    all_weights.push(last_weight as u8);
    let table_size = 1usize << max_bits;
    let mut entries = vec![
        HufEntry {
            symbol: 0,
            nb_bits: 0,
        };
        table_size
    ];
    let mut position = 0usize;
    // 重み w のシンボルは 2^(w-1) 個のテーブルエントリを占有する
    for weight in 1..=max_bits {
        for (symbol, &w) in all_weights.iter().enumerate() {
            if u32::from(w) == weight {
                let slots = 1usize << (weight - 1);
                let nb_bits = max_bits + 1 - weight;
                for slot in 0..slots {
                    entries[position + slot] = HufEntry {
                        symbol: symbol as u8,
                        nb_bits: nb_bits as u8,
                    };
                }
                position += slots;
            }
        }
    }
    // 合計が 2 の冪に一致しているので必ずテーブルがちょうど埋まる
    debug_assert_eq!(position, table_size);

    Ok(HuffmanTable {
        max_bits: max_bits as u8,
        entries,
    })
}

impl HuffmanTable {
    /// コード長の最大値 (ビット数) を返す。
    pub fn max_bits(&self) -> u8 {
        self.max_bits
    }

    /// 復号テーブルの実体を返す。長さは `2^max_bits` である。
    pub fn entries(&self) -> &[HufEntry] {
        &self.entries
    }

    /// 後方読みビットストリームからシンボルを 1 個復号する。
    ///
    /// 4 ストリームを交互に復号するために使う。ストリームの消費状態は
    /// 呼び出し側で `fully_consumed` と `overflowed` を確認する。
    #[inline(always)]
    pub fn decode_symbol(&self, reader: &mut BackwardBitReader<'_>) -> u8 {
        let max_bits = u32::from(self.max_bits);
        let index = reader.peek_bits(max_bits) as usize;
        debug_assert!(index < self.entries.len());
        let entry = self.entries[index];
        reader.skip_bits(u32::from(entry.nb_bits));
        entry.symbol
    }

    /// 1 回の先読みから最大 4 シンボルを復号し、`out` に書き込む。
    ///
    /// 戻り値は書き込んだシンボル数である。ビットリーダの先読みを
    /// シンボルごとにやり直さないため、4 ストリームの復号を高速化できる。
    ///
    #[inline(always)]
    pub(crate) fn decode_up_to_four(
        &self,
        reader: &mut BackwardBitReader<'_>,
        out: &mut [u8],
        count: usize,
    ) -> usize {
        let take = count.min(4).min(out.len());
        if take == 0 {
            return 0;
        }
        let max_bits = usize::from(self.max_bits);
        let bits = reader.peek_left_aligned(4 * u32::from(MAX_CODE_LENGTH));
        let mut used = 0usize;
        if take == 4 {
            // 4 シンボル分のコード長は合計 44 ビット以下なので、
            // 1 回の先読みで必ず収まる。
            let mut written = 0usize;
            while written < 4 {
                let index = ((bits << used) >> (64 - max_bits)) as usize;
                let entry = self.entries[index];
                out[written] = entry.symbol;
                used += usize::from(entry.nb_bits);
                written += 1;
            }
            reader.skip_bits(used as u32);
            return 4;
        }
        let mut written = 0usize;
        while written < take && used + max_bits <= 64 {
            let index = ((bits << used) >> (64 - max_bits)) as usize;
            let entry = self.entries[index];
            out[written] = entry.symbol;
            used += usize::from(entry.nb_bits);
            written += 1;
        }
        reader.skip_bits(used as u32);
        written
    }

    /// 後方読みビットストリームから `count` 個のシンボルを復号して `out` に追記する。
    ///
    /// ストリームが正確に消費されない場合はエラーを返す
    /// (RFC 8878 Section 4.2.2)。
    pub fn decode_stream(
        &self,
        reader: &mut BackwardBitReader<'_>,
        count: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        // 出力先を先に確保し、インデックスで書き込む
        // (シンボルごとの push と境界チェックを避けるため)。
        // 全バイトを復号して書き込むため、既存の内容は問題にならない。
        let out_start = out.len();
        out.resize(out_start + count, 0);
        // 4 ストリーム側と同じく、1 回の先読み (最大 44 ビット分) から
        // 最大 4 シンボルを取り出し、消費は 1 回の skip_bits にまとめる。
        // 末尾の消費検証は従来どおり最後に行う。
        let mut written = 0usize;
        while written < count {
            let batch = (count - written).min(4);
            let n = self.decode_up_to_four(
                reader,
                &mut out[out_start + written..out_start + written + batch],
                batch,
            );
            debug_assert!(n > 0, "batch decode must make progress");
            written += n;
        }
        if !reader.fully_consumed() || reader.overflowed() {
            // 有効ビットを使い切っていない、または先頭を超えて読んだ場合は不正
            return Err(Error::IncompleteBitstream);
        }
        Ok(())
    }
}
