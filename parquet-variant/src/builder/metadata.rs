// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::BuildHasher;

use arrow_schema::ArrowError;
use indexmap::{
    IndexMap,
    map::{RawEntryApiV1, raw_entry_v1::RawEntryMut},
};

use crate::{VARIANT_SPEC_VERSION, VariantMetadata, int_size};

/// Write little-endian integer to buffer
fn write_offset(buf: &mut Vec<u8>, value: usize, nbytes: u8) {
    let bytes = value.to_le_bytes();
    buf.extend_from_slice(&bytes[..nbytes as usize]);
}

fn metadata_layout(field_count: usize, name_bytes: usize) -> Option<(u8, usize)> {
    u32::try_from(field_count).ok()?;
    u32::try_from(name_bytes).ok()?;
    let width = int_size(field_count.max(name_bytes)) as u8;
    let size = field_count
        .checked_add(2)?
        .checked_mul(width as usize)?
        .checked_add(name_bytes)?
        .checked_add(1)?;
    Some((width, size))
}

/// Returns the serialized metadata size for a field count and total UTF-8 name length.
///
/// Returns `None` if the count or name offsets exceed the Variant format's four-byte
/// limit, or if the encoded size does not fit in a `usize`.
pub fn metadata_serialized_size(field_count: usize, name_bytes: usize) -> Option<usize> {
    metadata_layout(field_count, name_bytes).map(|(_, size)| size)
}

fn write_metadata_header<'a>(
    buffer: &mut Vec<u8>,
    field_count: usize,
    field_names: impl Iterator<Item = &'a str>,
    layout: (u8, usize),
    is_sorted: bool,
) {
    let (width, size) = layout;
    buffer.reserve(size);
    buffer.push(VARIANT_SPEC_VERSION | ((is_sorted as u8) << 4) | ((width - 1) << 6));
    write_offset(buffer, field_count, width);
    let mut offset = 0;
    for name in field_names {
        write_offset(buffer, offset, width);
        offset += name.len();
    }
    write_offset(buffer, offset, width);
}

/// Appends a metadata builder's current dictionary without changing its fields or IDs.
///
/// Field names retain their existing ID order, including duplicate names. Returns an
/// error if the dictionary exceeds the Variant format's size limits or the output
/// buffer would be too large. Errors leave the output buffer unchanged. Encoded
/// offsets are relative to the appended dictionary, not the existing buffer.
pub fn serialize_metadata(
    metadata: &dyn MetadataBuilder,
    buffer: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    let field_count = metadata.num_field_names();
    let too_large = || {
        ArrowError::InvalidArgumentError("Variant metadata exceeds its maximum encoded size".into())
    };
    metadata_layout(field_count, 0).ok_or_else(too_large)?;
    let names = (0..field_count).map(|id| metadata.field_name(id));
    let mut name_bytes = 0usize;
    let mut previous = None;
    let mut is_sorted = field_count != 0;
    for name in names.clone() {
        name_bytes = name_bytes.checked_add(name.len()).ok_or_else(too_large)?;
        if let Some(previous) = previous {
            is_sorted &= previous < name;
        }
        previous = Some(name);
    }
    let layout = metadata_layout(field_count, name_bytes).ok_or_else(too_large)?;
    buffer
        .len()
        .checked_add(layout.1)
        .filter(|size| isize::try_from(*size).is_ok())
        .ok_or_else(too_large)?;
    write_metadata_header(buffer, field_count, names.clone(), layout, is_sorted);
    for name in names {
        buffer.extend_from_slice(name.as_bytes());
    }
    Ok(())
}

/// A trait for building variant metadata dictionaries, to be used in conjunction with a
/// [`ValueBuilder`]. The trait provides methods for managing field names and their IDs, as well as
/// rolling back a failed builder operation that might have created new field ids.
///
/// [`ValueBuilder`]: crate::builder::ValueBuilder
pub trait MetadataBuilder: std::fmt::Debug {
    /// Attempts to register a field name, returning the corresponding (possibly newly-created)
    /// field id on success. Attempting to register the same field name twice will _generally_
    /// produce the same field id both times, but the variant spec does not actually require it.
    fn try_upsert_field_name(&mut self, field_name: &str) -> Result<u32, ArrowError>;

    /// Retrieves the field name for a given field id, which must be less than
    /// [`Self::num_field_names`]. Panics if the field id is out of bounds.
    fn field_name(&self, field_id: usize) -> &str;

    /// Compares the field names of two field ids, which must be less than
    /// [`Self::num_field_names`]. Panics if a field id is out of bounds.
    fn cmp_field_names(&self, field_a_id: u32, field_b_id: u32) -> Ordering {
        self.field_name(field_a_id as _)
            .cmp(self.field_name(field_b_id as _))
    }

    /// Returns the number of field names stored in this metadata builder. Any number less than this
    /// is a valid field id. The builder can be reverted back to this size later on (discarding any
    /// newer/higher field ids) by calling [`Self::truncate_field_names`].
    fn num_field_names(&self) -> usize;

    /// Reverts the field names to a previous size, discarding any newly out of bounds field ids.
    fn truncate_field_names(&mut self, new_size: usize);

    /// Finishes the current metadata dictionary, returning the new size of the underlying buffer.
    fn finish(&mut self) -> usize;
}

impl MetadataBuilder for WritableMetadataBuilder {
    fn try_upsert_field_name(&mut self, field_name: &str) -> Result<u32, ArrowError> {
        Ok(self.upsert_field_name(field_name))
    }
    fn field_name(&self, field_id: usize) -> &str {
        self.field_name(field_id)
    }
    fn num_field_names(&self) -> usize {
        self.num_field_names()
    }
    fn truncate_field_names(&mut self, new_size: usize) {
        self.field_names.truncate(new_size)
    }
    fn finish(&mut self) -> usize {
        self.finish()
    }
}

// Hashing the entire dictionary into `known_field_names` costs roughly 4-5 full linear scans
// (`metadata.len()` entries each). Spend up to this many full scans before switching to
// incremental caching.
const MAX_FULL_SCANS_BEFORE_CACHING: usize = 4;

/// A metadata builder that cannot register new field names, and merely returns the field id
/// associated with a known field name. This is useful for variant unshredding operations, where the
/// metadata column is fixed and -- per variant shredding spec -- already contains all field names
/// from the typed_value column. It is also useful when projecting a subset of fields from a variant
/// object value, since the bytes can be copied across directly without re-encoding their field ids.
///
/// NOTE: [`Self::finish`] is a no-op. If the intent is to make a copy of the underlying bytes each
/// time `finish` is called, a different trait impl will be needed.
#[derive(Debug)]
pub struct ReadOnlyMetadataBuilder<'m> {
    metadata: &'m VariantMetadata<'m>,
    // A cache that tracks field names this builder has already seen, because finding the field id
    // for a given field name is expensive -- O(n) for a large and unsorted metadata dictionary.
    // Field names borrowed from a sorted `metadata` bypass this cache; see
    // `VariantMetadata::borrowed_field_id`.
    known_field_names: HashMap<&'m [u8], u32>,
    // For sparse projections, a few linear scans cost less than hashing the dictionary.
    scan_budget: usize,
    // Once the budget runs out, all entries before next_id are cached.
    next_id: usize,
}

impl<'m> ReadOnlyMetadataBuilder<'m> {
    /// Creates a new read-only metadata builder from the given metadata dictionary.
    pub fn new(metadata: &'m VariantMetadata<'m>) -> Self {
        Self {
            metadata,
            known_field_names: HashMap::new(),
            scan_budget: metadata.len().saturating_mul(MAX_FULL_SCANS_BEFORE_CACHING),
            next_id: 0,
        }
    }

    fn find_and_cache(&mut self, name: &[u8]) -> Result<Option<u32>, ArrowError> {
        let view = self.metadata.view();
        // Budget exhausted: scan forward from `next_id`, caching every entry we pass so each
        // entry is visited at most once from here on.
        if !view.is_sorted() && self.scan_budget == 0 {
            for id in self.next_id..view.len() {
                let key = view.entry(id)?;
                self.next_id = id + 1;
                // Unsorted dictionaries can contain duplicates. Keep the first id.
                self.known_field_names.entry(key).or_insert(id as u32);
                if key == name {
                    return Ok(Some(id as u32));
                }
            }
            return Ok(None);
        }

        let found = view.find(name)?;
        if !view.is_sorted() {
            let visited = found.map_or(view.len(), |id| id as usize + 1);
            self.scan_budget = self.scan_budget.saturating_sub(visited);
        }
        if let Some(id) = found {
            self.known_field_names.insert(view.entry(id as usize)?, id);
        }
        Ok(found)
    }
}

impl MetadataBuilder for ReadOnlyMetadataBuilder<'_> {
    fn try_upsert_field_name(&mut self, field_name: &str) -> Result<u32, ArrowError> {
        // Callers that copy fields out of an object and back into the same metadata dictionary
        // (unshredding, shredding, and projection all do this) pass field names that are slices of
        // the dictionary itself. For a sorted dictionary those resolve without hashing or any
        // string comparison, which matters because this builder is often created per row and so
        // its `known_field_names` cache would otherwise be populated and discarded without ever
        // serving a lookup. An unsorted dictionary may hold duplicate entries, so it keeps using
        // the cache and the name-based search below.
        if let Some(field_id) = self.metadata.borrowed_field_id(field_name) {
            return Ok(field_id);
        }

        let name = field_name.as_bytes();
        if let Some(field_id) = self.known_field_names.get(name) {
            return Ok(*field_id);
        }

        self.find_and_cache(name)?.ok_or_else(|| {
            ArrowError::InvalidArgumentError(format!(
                "Field name '{field_name}' not found in metadata dictionary"
            ))
        })
    }
    fn field_name(&self, field_id: usize) -> &str {
        &self.metadata[field_id]
    }
    /// Compares the field names of two field ids, which must be less than
    /// [`Self::num_field_names`]. Panics if a field id is out of bounds.
    fn cmp_field_names(&self, field_a_id: u32, field_b_id: u32) -> Ordering {
        let view = self.metadata.view();
        let name = |id: u32| {
            view.entry(id as _)
                .expect("Invalid metadata dictionary entry")
        };
        // Byte order is `str` order, so the comparison needs no UTF-8 validation.
        name(field_a_id).cmp(name(field_b_id))
    }
    fn num_field_names(&self) -> usize {
        self.metadata.len()
    }
    fn truncate_field_names(&mut self, new_size: usize) {
        debug_assert_eq!(self.metadata.len(), new_size);
    }
    fn finish(&mut self) -> usize {
        self.metadata.bytes.len()
    }
}

/// Builder for constructing metadata for [`Variant`] values.
///
/// This is used internally by the [`VariantBuilder`] to construct the metadata
///
/// You can use an existing `Vec<u8>` as the metadata buffer by using the `from` impl.
///
/// [`Variant`]: crate::Variant
/// [`VariantBuilder`]: crate::VariantBuilder
#[derive(Default, Debug)]
pub struct WritableMetadataBuilder {
    // We use IndexMap as a set because its raw entry API lets us reuse the
    // lookup hash on a miss and get the insertion index as the field ID.
    pub(crate) field_names: IndexMap<String, ()>,

    pub(crate) is_sorted: bool,

    /// Output buffer. Metadata is written to the end of this buffer
    metadata_buffer: Vec<u8>,
}

impl WritableMetadataBuilder {
    /// Upsert field name to dictionary, return its ID
    pub fn upsert_field_name(&mut self, field_name: &str) -> u32 {
        let hash = self.field_names.hasher().hash_one(field_name);
        let entry = self
            .field_names
            .raw_entry_mut_v1()
            .from_key_hashed_nocheck(hash, field_name);
        let id = entry.index();

        if let RawEntryMut::Vacant(entry) = entry {
            entry.insert_hashed_nocheck(hash, field_name.to_string(), ());
            let n = self.num_field_names();

            // Dictionary sort order tracking:
            // - An empty dictionary is unsorted (ambiguous in spec but required by interop tests)
            // - A single-entry dictionary is trivially sorted
            // - Otherwise, an already-sorted dictionary becomes unsorted if the new entry breaks order
            self.is_sorted =
                n == 1 || self.is_sorted && (self.field_name(n - 2) < self.field_name(n - 1));
        }

        id as u32
    }

    /// The current length of the underlying metadata buffer
    pub fn offset(&self) -> usize {
        self.metadata_buffer.len()
    }

    /// Returns the number of field names stored in the metadata builder.
    /// Note: this method should be the only place to call `self.field_names.len()`
    ///
    /// # Panics
    ///
    /// If the number of field names exceeds the maximum allowed value for `u32`.
    fn num_field_names(&self) -> usize {
        let n = self.field_names.len();
        assert!(u32::try_from(n).is_ok());

        n
    }

    fn field_name(&self, i: usize) -> &str {
        self.field_names.get_index(i).unwrap().0
    }

    fn metadata_size(&self) -> usize {
        self.field_names.keys().map(|k| k.len()).sum()
    }

    /// Finalizes the metadata dictionary and appends its serialized bytes to the underlying buffer,
    /// returning the resulting [`Self::offset`]. The builder state is reset and ready to start
    /// building a new metadata dictionary.
    pub fn finish(&mut self) -> usize {
        let nkeys = self.num_field_names();

        // Calculate metadata size
        let total_dict_size = self.metadata_size();

        let metadata_buffer = &mut self.metadata_buffer;
        let is_sorted = std::mem::take(&mut self.is_sorted);
        let field_names = std::mem::take(&mut self.field_names);

        let layout = metadata_layout(nkeys, total_dict_size)
            .expect("Variant metadata exceeds its maximum encoded size");
        write_metadata_header(
            metadata_buffer,
            nkeys,
            field_names.keys().map(String::as_str),
            layout,
            is_sorted,
        );

        // Write string data
        for key in field_names.into_keys() {
            metadata_buffer.extend_from_slice(key.as_bytes());
        }

        metadata_buffer.len()
    }

    /// Returns the inner buffer, consuming self without finalizing any in progress metadata.
    pub fn into_inner(self) -> Vec<u8> {
        self.metadata_buffer
    }
}

impl<S: AsRef<str>> FromIterator<S> for WritableMetadataBuilder {
    fn from_iter<T: IntoIterator<Item = S>>(iter: T) -> Self {
        let mut this = Self::default();
        this.extend(iter);

        this
    }
}

impl<S: AsRef<str>> Extend<S> for WritableMetadataBuilder {
    fn extend<T: IntoIterator<Item = S>>(&mut self, iter: T) {
        let iter = iter.into_iter();
        let (min, _) = iter.size_hint();

        self.field_names.reserve(min);

        for field_name in iter {
            self.upsert_field_name(field_name.as_ref());
        }
    }
}

#[cfg(test)]
mod test {
    use super::{metadata_serialized_size, serialize_metadata};
    use crate::{
        ParentState, ValueBuilder, VariantMetadata,
        builder::{
            metadata::{MetadataBuilder, ReadOnlyMetadataBuilder, WritableMetadataBuilder},
            object::ObjectBuilder,
        },
    };
    use arrow_schema::ArrowError;

    #[test]
    fn test_metadata_serialized_size() {
        let dictionaries = [
            vec![],
            vec![String::new()],
            vec!["a".repeat(255)],
            vec!["챕".repeat(128)],
            vec!["a".repeat(65535)],
            vec!["a".repeat(65536)],
            (0..255).map(|i| format!("k{i:03}")).collect(),
            (0..256).map(|i| format!("k{i:03}")).collect(),
        ];
        for names in dictionaries {
            let size = metadata_serialized_size(names.len(), names.iter().map(String::len).sum());
            let mut builder = WritableMetadataBuilder::from_iter(names);
            let mut snapshot = Vec::new();
            serialize_metadata(&builder, &mut snapshot).unwrap();
            assert_eq!(size, Some(snapshot.len()));
            assert_eq!(size, Some(builder.finish()));
            assert_eq!(builder.into_inner(), snapshot);
        }
        assert_eq!(metadata_serialized_size(0, 0), Some(3));
        assert_eq!(metadata_serialized_size(usize::MAX, 0), None);
        assert_eq!(metadata_serialized_size(0, usize::MAX), None);
    }

    #[test]
    fn test_serialize_metadata_preserves_builder_and_ids() {
        for names in [["a", "z"], ["z", "a"]] {
            let mut builder = WritableMetadataBuilder::from_iter(["previous"]);
            let start = builder.finish();
            builder.extend(names);
            let mut buffer = vec![42, 43];
            serialize_metadata(&builder, &mut buffer).unwrap();
            assert_eq!(&buffer[..2], &[42, 43]);
            let snapshot = &buffer[2..];
            let metadata = VariantMetadata::try_new(snapshot).unwrap();
            assert_eq!(metadata.iter().collect::<Vec<_>>(), names);
            assert_eq!(metadata.is_sorted(), names[0] < names[1]);
            assert_eq!(builder.offset(), start);
            assert_eq!(builder.num_field_names(), 2);
            assert_eq!(builder.upsert_field_name(names[0]), 0);
            assert_eq!(builder.upsert_field_name(names[1]), 1);
            let end = builder.finish();
            assert_eq!(&builder.metadata_buffer[start..end], snapshot);
        }

        // A borrowed dictionary can contain repeated names with different IDs.
        let bytes = [1, 3, 0, 1, 2, 3, b'a', b'b', b'a'];
        let metadata = VariantMetadata::try_new(&bytes).unwrap();
        let borrowed = ReadOnlyMetadataBuilder::new(&metadata);
        let mut buffer = Vec::new();
        serialize_metadata(&borrowed, &mut buffer).unwrap();
        assert_eq!(buffer, bytes);
    }

    #[test]
    fn test_serialize_metadata_error_preserves_buffer() {
        // Exercise an unrepresentable field count without allocating that dictionary.
        #[derive(Debug)]
        struct TooManyFields;
        impl MetadataBuilder for TooManyFields {
            fn try_upsert_field_name(&mut self, _: &str) -> Result<u32, ArrowError> {
                unreachable!()
            }
            fn field_name(&self, _: usize) -> &str {
                unreachable!()
            }
            fn num_field_names(&self) -> usize {
                usize::MAX
            }
            fn truncate_field_names(&mut self, _: usize) {
                unreachable!()
            }
            fn finish(&mut self) -> usize {
                unreachable!()
            }
        }
        let mut buffer = vec![42, 43];
        let error = serialize_metadata(&TooManyFields, &mut buffer).unwrap_err();
        assert!(
            matches!(error, ArrowError::InvalidArgumentError(message) if message == "Variant metadata exceeds its maximum encoded size")
        );
        assert_eq!(buffer, [42, 43]);
    }

    #[test]
    fn test_metadata_builder_upsert_field_name() {
        let mut builder = WritableMetadataBuilder::default();
        for (names, sorted) in [
            (["", "apple", "banana"], true),
            (["banana", "", "apple"], false),
        ] {
            for (id, name) in names.iter().enumerate() {
                assert_eq!(builder.upsert_field_name(name), id as u32);
            }
            for (id, name) in names.iter().enumerate().rev() {
                assert_eq!(builder.upsert_field_name(name), id as u32);
            }
            let start = builder.offset();
            let end = builder.finish();
            let metadata = VariantMetadata::try_new(&builder.metadata_buffer[start..end]).unwrap();
            assert_eq!(metadata.iter().collect::<Vec<_>>(), names);
            assert_eq!(metadata.is_sorted(), sorted);
        }
    }

    #[test]
    fn test_metadata_builder_from_iter() {
        let metadata = WritableMetadataBuilder::from_iter(vec!["apple", "banana", "cherry"]);
        assert_eq!(metadata.num_field_names(), 3);
        assert_eq!(metadata.field_name(0), "apple");
        assert_eq!(metadata.field_name(1), "banana");
        assert_eq!(metadata.field_name(2), "cherry");
        assert!(metadata.is_sorted);

        let metadata = WritableMetadataBuilder::from_iter(["zebra", "apple", "banana"]);
        assert_eq!(metadata.num_field_names(), 3);
        assert_eq!(metadata.field_name(0), "zebra");
        assert_eq!(metadata.field_name(1), "apple");
        assert_eq!(metadata.field_name(2), "banana");
        assert!(!metadata.is_sorted);

        let metadata = WritableMetadataBuilder::from_iter(Vec::<&str>::new());
        assert_eq!(metadata.num_field_names(), 0);
        assert!(!metadata.is_sorted);
    }

    #[test]
    fn test_metadata_builder_extend() {
        let mut metadata = WritableMetadataBuilder::default();
        assert_eq!(metadata.num_field_names(), 0);
        assert!(!metadata.is_sorted);

        metadata.extend(["apple", "cherry"]);
        assert_eq!(metadata.num_field_names(), 2);
        assert_eq!(metadata.field_name(0), "apple");
        assert_eq!(metadata.field_name(1), "cherry");
        assert!(metadata.is_sorted);

        // extend with more field names that maintain sort order
        metadata.extend(vec!["dinosaur", "monkey"]);
        assert_eq!(metadata.num_field_names(), 4);
        assert_eq!(metadata.field_name(2), "dinosaur");
        assert_eq!(metadata.field_name(3), "monkey");
        assert!(metadata.is_sorted);

        // test extending with duplicate field names
        let initial_count = metadata.num_field_names();
        metadata.extend(["apple", "monkey"]);
        assert_eq!(metadata.num_field_names(), initial_count); // No new fields added
    }

    #[test]
    fn test_metadata_builder_extend_sort_order() {
        let mut metadata = WritableMetadataBuilder::default();

        metadata.extend(["middle"]);
        assert!(metadata.is_sorted);

        metadata.extend(["zebra"]);
        assert!(metadata.is_sorted);

        // add field that breaks sort order
        metadata.extend(["apple"]);
        assert!(!metadata.is_sorted);
    }

    #[test]
    fn test_metadata_builder_from_iter_with_string_types() {
        // &str
        let metadata = WritableMetadataBuilder::from_iter(["a", "b", "c"]);
        assert_eq!(metadata.num_field_names(), 3);

        // string
        let metadata = WritableMetadataBuilder::from_iter(vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
        ]);
        assert_eq!(metadata.num_field_names(), 3);

        // mixed types (anything that implements AsRef<str>)
        let field_names: Vec<Box<str>> = vec!["a".into(), "b".into(), "c".into()];
        let metadata = WritableMetadataBuilder::from_iter(field_names);
        assert_eq!(metadata.num_field_names(), 3);
    }

    #[test]
    fn test_unsorted_metadata_keeps_first_id() {
        // Unsorted dictionary with entries ["a", "", "a", "b", "c"].
        let metadata =
            VariantMetadata::try_new(&[1, 5, 0, 1, 1, 2, 3, 4, b'a', b'a', b'b', b'c']).unwrap();
        let mut builder = ReadOnlyMetadataBuilder::new(&metadata);
        builder.scan_budget = metadata.len();
        assert_eq!(builder.try_upsert_field_name("c").unwrap(), 4);
        assert_eq!(builder.try_upsert_field_name("").unwrap(), 1);
        assert_eq!(builder.try_upsert_field_name("b").unwrap(), 3);
        assert_eq!(builder.try_upsert_field_name(&metadata[2]).unwrap(), 0);
        assert!(builder.try_upsert_field_name("missing").is_err());
    }

    #[test]
    fn test_unsorted_cache_stops_at_invalid_offset() {
        // Invalid UTF-8 before "a" and an invalid offset after it.
        let metadata = VariantMetadata::new(&[1, 4, 0, 1, 2, 99, 2, 0xff, b'a']);
        let mut builder = ReadOnlyMetadataBuilder::new(&metadata);
        builder.scan_budget = 0;
        assert_eq!(builder.try_upsert_field_name("a").unwrap(), 1);
        assert_eq!(builder.next_id, 2);
        assert!(builder.try_upsert_field_name("missing").is_err());
        assert_eq!(builder.next_id, 2);
    }

    #[test]
    fn test_read_only_metadata_builder_fails_on_unknown_field() {
        // Create metadata with only one field
        let mut default_builder = WritableMetadataBuilder::default();
        default_builder.upsert_field_name("known_field");
        default_builder.finish();
        let metadata_bytes = default_builder.into_inner();

        // Use the metadata to build new variant values
        let metadata = VariantMetadata::try_new(&metadata_bytes).unwrap();
        let mut metadata_builder = ReadOnlyMetadataBuilder::new(&metadata);
        let mut value_builder = ValueBuilder::new();

        {
            let state = ParentState::variant(&mut value_builder, &mut metadata_builder);
            let mut obj = ObjectBuilder::new(state, false);

            // This should succeed
            obj.insert("known_field", "value");

            // This should fail because "unknown_field" is not in the metadata
            let result = obj.try_insert("unknown_field", "value");
            assert!(result.is_err());
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("Field name 'unknown_field' not found")
            );
        }
    }
}
