// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`VariantArrayBuilder`] implementation

use crate::VariantArray;
use arrow::array::builder::make_view;
use arrow::array::{ArrayRef, BinaryViewArray, NullBufferBuilder, StructArray};
use arrow::buffer::Buffer;
use arrow_schema::{ArrowError, DataType, Field, Fields};
use parquet_variant::{
    BuilderSpecificState, EMPTY_VARIANT_METADATA_BYTES, ListBuilder, MetadataBuilder,
    ObjectBuilder, Variant, VariantBuilder, VariantBuilderExt, VariantMetadata,
};
use parquet_variant::{
    ParentState, ReadOnlyMetadataBuilder, ValueBuilder, WritableMetadataBuilder,
    metadata_serialized_size, serialize_metadata,
};
use std::sync::Arc;

/// A builder for [`VariantArray`]
///
/// This builder is used to construct a `VariantArray` and allows APIs for
/// adding metadata
///
/// This builder always creates a `VariantArray` using [`BinaryViewArray`] for both
/// the metadata and value fields.
///
/// `VariantArrayBuilder` implements [`VariantBuilderExt`], so you append values
/// and nested objects or lists the same way as when building a single
/// [`Variant`] value with [`VariantBuilder`], rather than constructing a
/// `VariantBuilder` per row.
///
/// [`VariantBuilder`]: parquet_variant::VariantBuilder
/// [`VariantBuilderExt`]: parquet_variant::VariantBuilderExt
///
/// # TODO
/// 1. Support shredding: <https://github.com/apache/arrow-rs/issues/7895>
///
/// ## Example:
/// ```
/// # use arrow::array::Array;
/// # use parquet_variant::{Variant, VariantBuilder, VariantBuilderExt};
/// # use parquet_variant_compute::VariantArrayBuilder;
/// # use parquet_variant::ShortString;
/// // Create a new VariantArrayBuilder with a capacity of 100 rows
/// let mut builder = VariantArrayBuilder::new(100);
/// // append variant values
/// builder.append_variant(Variant::from(42));
/// // append a null row (note not a Variant::Null)
/// builder.append_null();
/// // append an object to the builder using VariantBuilderExt methods directly
/// builder.new_object()
///   .with_field("foo", "bar")
///   .finish();
///
/// // bulk insert a list of values
/// // `Option::None` is a null value
/// builder.extend([None, Some(Variant::from("norm"))]);
///
/// // create the final VariantArray
/// let variant_array = builder.build();
/// assert_eq!(variant_array.len(), 5);
/// // // Access the values
/// // row 1 is not null and is an integer
/// assert!(!variant_array.is_null(0));
/// assert_eq!(variant_array.value(0), Variant::from(42i32));
/// // row 1 is null
/// assert!(variant_array.is_null(1));
/// // row 2 is not null and is an object
/// assert!(!variant_array.is_null(2));
/// let value = variant_array.value(2);
/// let obj = value.as_object().expect("expected object");
/// assert_eq!(obj.get("foo"), Some(Variant::from("bar")));
/// // row 3 is null
/// assert!(variant_array.is_null(3));
/// // row 4 is not null and is a short string
/// assert!(!variant_array.is_null(4));
/// let value = variant_array.value(4);
/// assert_eq!(value, Variant::ShortString(ShortString::try_new("norm").unwrap()));
/// ```
#[derive(Debug)]
pub struct VariantArrayBuilder {
    /// Nulls
    nulls: NullBufferBuilder,
    /// builder for all the metadata
    metadata_builder: WritableMetadataBuilder,
    metadata: ArrayMetadata,
    /// builder for values
    value_builder: ValueBuilder,
    /// ending offset for each serialized variant value in the buffer
    value_offsets: Vec<usize>,
    /// The fields of the final `StructArray`
    ///
    /// TODO: 1) Add extension type metadata
    /// TODO: 2) Add support for shredding
    fields: Fields,
}

#[derive(Debug)]
enum ArrayMetadata {
    RowLocal(Vec<usize>),
    Shared(Box<SharedMetadata>),
}

#[derive(Debug)]
struct SharedMetadata {
    max_bytes: usize,
    field_count: usize,
    name_bytes: usize,
    // None refers to the dictionary finalized at build; Some is row-local metadata.
    ranges: Vec<Option<(usize, usize)>>,
    metadata: Vec<u8>,
}

impl SharedMetadata {
    fn finish_row(
        &mut self,
        metadata_builder: &mut dyn MetadataBuilder,
        value_builder: &mut ValueBuilder,
        previous_offset: usize,
    ) -> usize {
        let field_count = metadata_builder.num_field_names();
        let name_bytes = (self.field_count..field_count).try_fold(self.name_bytes, |size, id| {
            size.checked_add(metadata_builder.field_name(id).len())
        });
        let name_bytes = name_bytes.filter(|bytes| {
            metadata_serialized_size(field_count, *bytes).is_some_and(|size| size <= self.max_bytes)
        });

        if let Some(name_bytes) = name_bytes {
            self.field_count = field_count;
            self.name_bytes = name_bytes;
            self.ranges.push(None);
        } else {
            // The row already uses shared IDs. Decode against the same dictionary
            // and use the existing builder to give the fallback row its own IDs.
            let mut dictionary = Vec::new();
            serialize_metadata(metadata_builder, &mut dictionary)
                .expect("Variant metadata exceeds its maximum encoded size");
            let mut values = std::mem::take(value_builder).into_inner();
            // Both byte slices were produced by the existing Variant builders.
            let row = Variant::new(&dictionary, &values[previous_offset..]);
            let mut fallback = VariantBuilder::new();
            fallback.append_value(row);
            let (metadata, value) = fallback.finish();

            values.truncate(previous_offset);
            values.extend_from_slice(&value);
            *value_builder = ValueBuilder::from(values);
            let start = self.metadata.len();
            self.metadata.extend_from_slice(&metadata);
            self.ranges.push(Some((start, self.metadata.len())));
            metadata_builder.truncate_field_names(self.field_count);
        }
        value_builder.offset()
    }

    fn build_metadata(mut self, builder: WritableMetadataBuilder) -> BinaryViewArray {
        let shared_start = self.metadata.len();
        if self.ranges.iter().any(Option::is_none) {
            serialize_metadata(&builder, &mut self.metadata)
                .expect("Variant metadata exceeds its maximum encoded size");
        }
        assert!(self.metadata.len() < u32::MAX as usize);
        let buffer = Buffer::from(self.metadata);
        let shared_view = make_view(&buffer[shared_start..], 0, shared_start as u32);
        let views = self
            .ranges
            .into_iter()
            .map(|range| match range {
                None => shared_view,
                Some((start, end)) => make_view(&buffer[start..end], 0, start as u32),
            })
            .collect::<Vec<_>>();
        BinaryViewArray::new(views.into(), vec![buffer], None)
    }
}

impl VariantArrayBuilder {
    pub fn new(row_capacity: usize) -> Self {
        Self::with_metadata(
            row_capacity,
            ArrayMetadata::RowLocal(Vec::with_capacity(row_capacity)),
        )
    }

    /// Creates a builder that shares metadata between rows up to a serialized byte limit.
    ///
    /// Completed rows share the union of their field names while that dictionary fits
    /// within `max_dictionary_bytes`. A row that would exceed the limit is re-encoded
    /// with its own dictionary; later rows can continue using the shared dictionary.
    /// The limit does not bound row-local dictionaries, values, hash-table capacity or
    /// temporary allocations.
    /// Limits below three bytes disable sharing, including for an empty dictionary.
    ///
    /// Sharing can increase field-ID widths and is intended for rows with mostly the
    /// same field names. Use [`Self::new`] when rows frequently introduce unrelated names.
    pub fn new_with_shared_metadata(row_capacity: usize, max_dictionary_bytes: usize) -> Self {
        if max_dictionary_bytes < EMPTY_VARIANT_METADATA_BYTES.len() {
            return Self::new(row_capacity);
        }
        Self::with_metadata(
            row_capacity,
            ArrayMetadata::Shared(Box::new(SharedMetadata {
                max_bytes: max_dictionary_bytes,
                field_count: 0,
                name_bytes: 0,
                ranges: Vec::with_capacity(row_capacity),
                metadata: Vec::new(),
            })),
        )
    }

    fn with_metadata(row_capacity: usize, metadata: ArrayMetadata) -> Self {
        // The subfields are expected to be non-nullable according to the parquet variant spec.
        let metadata_field = Field::new("metadata", DataType::BinaryView, false);
        let value_field = Field::new("value", DataType::BinaryView, false);
        Self {
            nulls: NullBufferBuilder::new(row_capacity),
            metadata_builder: WritableMetadataBuilder::default(),
            metadata,
            value_builder: ValueBuilder::new(),
            value_offsets: Vec::with_capacity(row_capacity),
            fields: Fields::from(vec![metadata_field, value_field]),
        }
    }

    /// Build the final builder
    pub fn build(self) -> VariantArray {
        let Self {
            mut nulls,
            metadata_builder,
            metadata,
            value_builder,
            value_offsets,
            fields,
        } = self;

        let metadata_array = match metadata {
            ArrayMetadata::RowLocal(offsets) => {
                binary_view_array_from_buffers(metadata_builder.into_inner(), offsets)
            }
            ArrayMetadata::Shared(shared) => (*shared).build_metadata(metadata_builder),
        };
        let value_array = binary_view_array_from_buffers(value_builder.into_inner(), value_offsets);

        // The build the final struct array
        let inner = StructArray::new(
            fields,
            vec![
                Arc::new(metadata_array) as ArrayRef,
                Arc::new(value_array) as ArrayRef,
            ],
            nulls.finish(),
        );
        // TODO add arrow extension type metadata

        VariantArray::try_new(&inner).expect("valid VariantArray by construction")
    }

    /// Appends a null row to the builder.
    pub fn append_null(&mut self) {
        self.append_nulls(1);
    }

    /// Appends `n` null rows to the builder.
    pub fn append_nulls(&mut self, n: usize) {
        self.nulls.append_n_nulls(n);
        // The subfields are expected to be non-nullable according to the parquet variant spec.
        match &mut self.metadata {
            ArrayMetadata::RowLocal(offsets) => {
                let metadata_offset = self.metadata_builder.offset();
                offsets.extend(std::iter::repeat_n(metadata_offset, n));
            }
            ArrayMetadata::Shared(shared) => {
                shared.ranges.extend(std::iter::repeat_n(Some((0, 0)), n));
            }
        }
        self.value_offsets
            .extend(std::iter::repeat_n(self.value_builder.offset(), n));
    }

    /// Append the [`Variant`] to the builder as the next row
    pub fn append_variant(&mut self, variant: Variant) {
        ValueBuilder::append_variant(self.parent_state(), variant);
    }

    /// Creates a builder-specific parent state
    fn parent_state(&mut self) -> ParentState<'_, ArrayBuilderState<'_>> {
        let state = ArrayBuilderState {
            metadata: &mut self.metadata,
            value_offsets: &mut self.value_offsets,
            nulls: &mut self.nulls,
        };

        ParentState::new(&mut self.value_builder, &mut self.metadata_builder, state)
    }
}

impl<'m, 'v> Extend<Option<Variant<'m, 'v>>> for VariantArrayBuilder {
    fn extend<T: IntoIterator<Item = Option<Variant<'m, 'v>>>>(&mut self, iter: T) {
        for v in iter {
            match v {
                Some(v) => self.append_variant(v),
                None => self.append_null(),
            }
        }
    }
}

/// Builder-specific state for array building that manages array-level offsets and nulls. See
/// [`VariantBuilderExt`] for details.
#[derive(Debug)]
pub struct ArrayBuilderState<'a> {
    metadata: &'a mut ArrayMetadata,
    value_offsets: &'a mut Vec<usize>,
    nulls: &'a mut NullBufferBuilder,
}

// All changes are pending until finalized
impl BuilderSpecificState for ArrayBuilderState<'_> {
    fn finish(
        &mut self,
        metadata_builder: &mut dyn MetadataBuilder,
        value_builder: &mut ValueBuilder,
    ) {
        let value_offset = match &mut *self.metadata {
            ArrayMetadata::RowLocal(offsets) => {
                offsets.push(metadata_builder.finish());
                value_builder.offset()
            }
            ArrayMetadata::Shared(shared) => shared.finish_row(
                metadata_builder,
                value_builder,
                self.value_offsets.last().copied().unwrap_or(0),
            ),
        };
        self.value_offsets.push(value_offset);
        self.nulls.append_non_null();
    }
}

impl VariantBuilderExt for VariantArrayBuilder {
    type State<'a>
        = ArrayBuilderState<'a>
    where
        Self: 'a;

    /// Appending NULL to a variant array produces an actual NULL value
    fn append_null(&mut self) {
        self.append_null();
    }

    fn append_value<'m, 'v>(&mut self, value: impl Into<Variant<'m, 'v>>) {
        self.append_variant(value.into());
    }

    fn try_append_value<'m, 'v>(
        &mut self,
        value: impl Into<Variant<'m, 'v>>,
    ) -> Result<(), ArrowError> {
        ValueBuilder::try_append_variant(self.parent_state(), value.into())
    }

    fn try_new_list(&mut self) -> Result<ListBuilder<'_, Self::State<'_>>, ArrowError> {
        Ok(ListBuilder::new(self.parent_state(), false))
    }

    fn try_new_object(&mut self) -> Result<ObjectBuilder<'_, Self::State<'_>>, ArrowError> {
        Ok(ObjectBuilder::new(self.parent_state(), false))
    }
}

/// A builder for creating only the value column of a [`VariantArray`]
///
/// This builder is used when you have existing metadata and only need to build
/// the value column. It's useful for scenarios like variant unshredding, data
/// transformation, or filtering where you want to reuse existing metadata.
///
/// The builder produces a [`BinaryViewArray`] that can be combined with existing
/// metadata to create a complete [`VariantArray`].
///
/// # Example:
/// ```
/// # use arrow::array::Array;
/// # use parquet_variant::{Variant};
/// # use parquet_variant_compute::VariantValueArrayBuilder;
/// // Create a variant value builder for 10 rows
/// let mut builder = VariantValueArrayBuilder::new(10);
///
/// // Append some values with their corresponding metadata, which the
/// // builder takes advantage of to avoid creating new metadata.
/// builder.append_value(Variant::from(42));
/// builder.append_null();
/// builder.append_value(Variant::from("hello"));
///
/// // Build the final value array
/// let value_array = builder.build().unwrap();
/// assert_eq!(value_array.len(), 3);
/// ```
#[derive(Debug)]
pub struct VariantValueArrayBuilder {
    value_builder: ValueBuilder,
    value_offsets: Vec<usize>,
    nulls: NullBufferBuilder,
}

impl VariantValueArrayBuilder {
    /// Create a new `VariantValueArrayBuilder` with the specified row capacity
    pub fn new(row_capacity: usize) -> Self {
        Self {
            value_builder: ValueBuilder::new(),
            value_offsets: Vec::with_capacity(row_capacity),
            nulls: NullBufferBuilder::new(row_capacity),
        }
    }

    /// Build the final value array
    ///
    /// Returns a [`BinaryViewArray`] containing the serialized variant values.
    /// This can be combined with existing metadata to create a complete [`VariantArray`].
    pub fn build(mut self) -> Result<BinaryViewArray, ArrowError> {
        let value_buffer = self.value_builder.into_inner();
        let mut array = binary_view_array_from_buffers(value_buffer, self.value_offsets);
        if let Some(nulls) = self.nulls.finish() {
            let (views, buffers, _) = array.into_parts();
            array = BinaryViewArray::try_new(views, buffers, Some(nulls))?;
        }
        Ok(array)
    }

    /// Append a null row to the builder
    ///
    /// WARNING: It is only valid to call this method when building the `value` field of a shredded
    /// variant column (which is nullable). The `value` field of a binary (unshredded) variant
    /// column is non-nullable, and callers should instead invoke [`Self::append_value`] with
    /// `Variant::Null`, passing the appropriate metadata value.
    pub fn append_null(&mut self) {
        self.value_offsets.push(self.value_builder.offset());
        self.nulls.append_null();
    }

    /// Append a variant value with its corresponding metadata
    ///
    /// # Arguments
    /// * `value` - The variant value to append
    /// * `metadata` - The metadata dictionary for this variant (used for field name resolution)
    ///
    /// # Returns
    /// * `Ok(())` if the value was successfully appended
    /// * `Err(ArrowError)` if the variant contains field names not found in the metadata
    ///
    /// # Example
    /// ```
    /// # use parquet_variant::Variant;
    /// # use parquet_variant_compute::VariantValueArrayBuilder;
    /// let mut builder = VariantValueArrayBuilder::new(10);
    /// builder.append_value(Variant::from(42));
    /// ```
    pub fn append_value(&mut self, value: Variant<'_, '_>) {
        // NOTE: Have to clone because the builder consumes `value`
        self.builder_ext(&value.metadata().clone())
            .append_value(value);
    }

    /// Creates a builder-specific parent state.
    ///
    /// For example, this can be useful for code that wants to copy a subset of fields from an
    /// object `value` as a new row of `value_array_builder`:
    ///
    /// ```no_run
    /// # use parquet_variant::{ObjectBuilder, ReadOnlyMetadataBuilder, Variant};
    /// # use parquet_variant_compute::VariantValueArrayBuilder;
    /// # let value = Variant::Null;
    /// # let mut value_array_builder = VariantValueArrayBuilder::new(0);
    /// # fn should_keep(field_name: &str) -> bool { todo!() };
    /// let Variant::Object(obj) = value else {
    ///     panic!("Not a variant object");
    /// };
    /// let mut metadata_builder = ReadOnlyMetadataBuilder::new(&obj.metadata);
    /// let state = value_array_builder.parent_state(&mut metadata_builder);
    /// let mut object_builder = ObjectBuilder::new(state, false);
    /// for (field_name, field_value) in obj.iter() {
    ///     if should_keep(field_name) {
    ///         object_builder.insert_bytes(field_name, field_value);
    ///     }
    /// }
    ///  object_builder.finish(); // appends the filtered object
    /// ```
    pub fn parent_state<'a>(
        &'a mut self,
        metadata_builder: &'a mut dyn MetadataBuilder,
    ) -> ParentState<'a, ValueArrayBuilderState<'a>> {
        let state = ValueArrayBuilderState {
            value_offsets: &mut self.value_offsets,
            nulls: &mut self.nulls,
        };

        ParentState::new(&mut self.value_builder, metadata_builder, state)
    }

    /// Creates a thin [`VariantBuilderExt`] wrapper for this builder, which hides the `metadata`
    /// parameter (similar to the way [`parquet_variant::ObjectFieldBuilder`] hides field names).
    pub fn builder_ext<'a>(
        &'a mut self,
        metadata: &'a VariantMetadata<'a>,
    ) -> VariantValueArrayBuilderExt<'a> {
        VariantValueArrayBuilderExt {
            metadata_builder: ReadOnlyMetadataBuilder::new(metadata),
            value_builder: self,
        }
    }
}

/// Builder-specific state for array building that manages array-level offsets and nulls. See
/// [`VariantBuilderExt`] for details.
#[derive(Debug)]
pub struct ValueArrayBuilderState<'a> {
    value_offsets: &'a mut Vec<usize>,
    nulls: &'a mut NullBufferBuilder,
}

// All changes are pending until finalized
impl BuilderSpecificState for ValueArrayBuilderState<'_> {
    fn finish(
        &mut self,
        _metadata_builder: &mut dyn MetadataBuilder,
        value_builder: &mut ValueBuilder,
    ) {
        self.value_offsets.push(value_builder.offset());
        self.nulls.append_non_null();
    }
}

/// A thin [`VariantBuilderExt`] wrapper that hides the short-lived (per-row)
/// [`ReadOnlyMetadataBuilder`] instances that [`VariantValueArrayBuilder`] requires.
pub struct VariantValueArrayBuilderExt<'a> {
    metadata_builder: ReadOnlyMetadataBuilder<'a>,
    value_builder: &'a mut VariantValueArrayBuilder,
}

impl<'a> VariantValueArrayBuilderExt<'a> {
    /// Creates a new instance from a metadata builder and a reference to a variant value builder.
    pub fn new(
        metadata_builder: ReadOnlyMetadataBuilder<'a>,
        value_builder: &'a mut VariantValueArrayBuilder,
    ) -> Self {
        Self {
            metadata_builder,
            value_builder,
        }
    }
}

impl VariantBuilderExt for VariantValueArrayBuilderExt<'_> {
    type State<'b>
        = ValueArrayBuilderState<'b>
    where
        Self: 'b;

    /// Appending NULL produces `Variant::Null`, because the `value` column of an unshredded variant
    /// is non-nullable. Use [`VariantValueArrayBuilder::append_null`] for a shredded column.
    fn append_null(&mut self) {
        self.append_value(Variant::Null);
    }

    fn append_value<'m, 'v>(&mut self, value: impl Into<Variant<'m, 'v>>) {
        let state = self.value_builder.parent_state(&mut self.metadata_builder);
        ValueBuilder::append_variant_bytes(state, value.into());
    }

    fn try_new_list(&mut self) -> Result<ListBuilder<'_, Self::State<'_>>, ArrowError> {
        let state = self.value_builder.parent_state(&mut self.metadata_builder);
        Ok(ListBuilder::new(state, false))
    }

    fn try_new_object(&mut self) -> Result<ObjectBuilder<'_, Self::State<'_>>, ArrowError> {
        let state = self.value_builder.parent_state(&mut self.metadata_builder);
        Ok(ObjectBuilder::new(state, false))
    }
}

fn binary_view_array_from_buffers(buffer: Vec<u8>, offsets: Vec<usize>) -> BinaryViewArray {
    // Each builder records the current buffer length after appending a row, so offsets are
    // monotonically increasing and bounded by the final buffer length.
    assert!(buffer.len() < u32::MAX as usize);

    let buffer = Buffer::from(buffer);
    let mut views = Vec::with_capacity(offsets.len());
    let mut start = 0_usize;
    for end in offsets {
        views.push(make_view(&buffer[start..end], 0, start as u32));
        start = end;
    }

    // SAFETY: `make_view` constructs every view from an in-bounds slice of buffer 0, and there
    // are no nulls. The buffer length check above guarantees every offset fits in a `u32`.
    unsafe { BinaryViewArray::new_unchecked(views.into(), vec![buffer].into(), None) }
}

#[cfg(test)]
mod test {
    use super::*;
    use arrow::array::Array;
    use parquet_variant::{ShortString, Variant, VariantMetadata};
    use parquet_variant_json::{VariantToJson, append_json};
    use serde_json::{Value, json};

    fn build_json(docs: &[Value], cap: Option<usize>) -> VariantArray {
        let mut builder = match cap {
            None => VariantArrayBuilder::new(docs.len()),
            Some(cap) => VariantArrayBuilder::new_with_shared_metadata(docs.len(), cap),
        };
        for doc in docs {
            append_json(doc, &mut builder).unwrap();
        }
        builder.build()
    }

    fn metadata(array: &VariantArray) -> &BinaryViewArray {
        array.metadata_column().as_any().downcast_ref().unwrap()
    }

    fn check_rows(array: &VariantArray, expected: &[Option<Value>]) {
        array.inner().to_data().validate_full().unwrap();
        assert_eq!(array.len(), expected.len());
        assert_eq!(array.metadata_column().null_count(), 0);
        assert_eq!(array.value_column().null_count(), 0);
        for (i, expected) in expected.iter().enumerate() {
            assert_eq!(array.is_null(i), expected.is_none());
            if let Some(expected) = expected {
                assert_eq!(&array.value(i).to_json_value().unwrap(), expected);
            }
        }
    }

    #[test]
    fn test_shared_metadata_json_outlier() {
        let docs = [
            json!({"common_key": "common_key"}),
            json!({"common_key": 2}),
            json!({"outlier": [{"nested": 3}], "common_key": "outlier"}),
            json!({"common_key": 4}),
        ];
        let ordinary = build_json(&docs, None);
        let cap = metadata(&ordinary).value(0).len();
        let shared = build_json(&docs, Some(cap));
        check_rows(&shared, &docs.map(Some));
        let column = metadata(&shared);
        assert_eq!(column.value(0).len(), cap);
        assert_eq!(column.views()[0], column.views()[1]);
        assert_eq!(column.views()[0], column.views()[3]);
        assert_eq!(column.value(2), metadata(&ordinary).value(2));
        assert_eq!(column.data_buffers()[0].len(), cap + column.value(2).len());
    }

    #[test]
    fn test_shared_metadata_small_cap() {
        let docs = [json!({}), json!({}), json!({"a": 1})];
        for cap in [0, 2, 3, usize::MAX] {
            let array = build_json(&docs, Some(cap));
            check_rows(&array, &docs.clone().map(Some));
            let stored: usize = metadata(&array)
                .data_buffers()
                .iter()
                .map(|b| b.len())
                .sum();
            if cap < 3 {
                assert_eq!(stored, 11);
            } else if cap == 3 {
                assert_eq!(stored, 8);
                assert_eq!(metadata(&array).value(0), EMPTY_VARIANT_METADATA_BYTES);
            }
        }
    }

    #[test]
    fn test_shared_metadata_exact_cap() {
        let docs = [json!({"a": 1}), json!({"b": 2}), json!({"a": 3})];
        let exact = build_json(&docs, Some(7));
        let below = build_json(&docs, Some(6));
        check_rows(&exact, &docs.clone().map(Some));
        check_rows(&below, &docs.map(Some));
        assert_eq!(metadata(&exact).value(0), metadata(&exact).value(1));
        assert_ne!(metadata(&below).value(0), metadata(&below).value(1));
    }

    #[test]
    fn test_shared_metadata_field_id_width() {
        let names: serde_json::Map<_, _> =
            (0..256).map(|i| (format!("k{i:03}"), json!(i))).collect();
        let docs = [
            Value::Object(names),
            json!({"k256": 256}),
            json!({"k000": 0}),
        ];
        let cap = metadata_serialized_size(257, 257 * 4).unwrap();
        let array = build_json(&docs, Some(cap));
        check_rows(&array, &docs.map(Some));
        assert_eq!(
            VariantMetadata::try_new(metadata(&array).value(0))
                .unwrap()
                .len(),
            257
        );
    }

    #[test]
    fn test_shared_metadata_cancelled_object() {
        let mut builder = VariantArrayBuilder::new_with_shared_metadata(2, 14);
        builder
            .try_new_object()
            .unwrap()
            .with_field("shared_key", 1)
            .finish();
        {
            let mut object = builder.try_new_object().unwrap();
            object.insert("discarded", 2);
        }
        builder
            .try_new_object()
            .unwrap()
            .with_field("shared_key", 3)
            .finish();
        let array = builder.build();
        check_rows(
            &array,
            &[
                Some(json!({"shared_key": 1})),
                Some(json!({"shared_key": 3})),
            ],
        );
        assert_eq!(metadata(&array).data_buffers()[0].len(), 14);
    }

    #[test]
    fn test_shared_metadata_failed_object() {
        let mut builder = VariantArrayBuilder::new_with_shared_metadata(2, 14);
        builder
            .try_new_object()
            .unwrap()
            .with_field("shared_key", 1)
            .finish();
        {
            let mut object = builder
                .try_new_object()
                .unwrap()
                .with_validate_unique_fields(true);
            object.try_insert("discarded", 2).unwrap();
            let error = object.try_insert("discarded", 3).unwrap_err();
            assert!(
                matches!(error, ArrowError::InvalidArgumentError(message) if message == "Duplicate field name: discarded")
            );
        }
        builder
            .try_new_object()
            .unwrap()
            .with_field("shared_key", 4)
            .finish();
        let array = builder.build();
        check_rows(
            &array,
            &[
                Some(json!({"shared_key": 1})),
                Some(json!({"shared_key": 4})),
            ],
        );
        assert_eq!(metadata(&array).data_buffers()[0].len(), 14);
    }

    #[test]
    fn test_shared_metadata_null_offsets_after_outlier() {
        let mut builder = VariantArrayBuilder::new_with_shared_metadata(7, 5);
        builder
            .try_new_object()
            .unwrap()
            .with_field("a", 1)
            .finish();
        builder.append_null();
        builder
            .try_new_object()
            .unwrap()
            .with_field("outlier", 2)
            .finish();
        builder.append_nulls(2);
        builder
            .try_new_object()
            .unwrap()
            .with_field("a", 3)
            .finish();
        builder.append_variant(Variant::Null);
        check_rows(
            &builder.build(),
            &[
                Some(json!({"a": 1})),
                None,
                Some(json!({"outlier": 2})),
                None,
                None,
                Some(json!({"a": 3})),
                Some(json!(null)),
            ],
        );
    }

    #[test]
    fn test_shared_metadata_empty_and_null_arrays() {
        for rows in [0, 3] {
            let mut builder = VariantArrayBuilder::new_with_shared_metadata(rows, 5);
            builder.append_nulls(rows);
            check_rows(&builder.build(), &vec![None; rows]);
        }
    }

    /// Test that both the metadata and value buffers are non nullable
    #[test]
    fn test_variant_array_builder_non_nullable() {
        let mut builder = VariantArrayBuilder::new(10);

        builder.extend([
            None, // should not panic
            Some(Variant::from(42_i32)),
        ]);

        let variant_array = builder.build();

        assert_eq!(variant_array.len(), 2);
        assert!(variant_array.is_null(0));
        assert!(!variant_array.is_null(1));
        assert_eq!(variant_array.value(1), Variant::from(42i32));

        // the metadata and value fields of non shredded variants should not be null
        assert!(variant_array.metadata_column().nulls().is_none());
        assert!(variant_array.value_column().nulls().is_none());
        let DataType::Struct(fields) = variant_array.data_type() else {
            panic!("Expected VariantArray to have Struct data type");
        };
        for field in fields {
            assert!(
                !field.is_nullable(),
                "Field {} should be non-nullable",
                field.name()
            );
        }
    }

    /// Test using appending variants to the array builder
    #[test]
    fn test_variant_array_builder() {
        let mut builder = VariantArrayBuilder::new(10);
        builder.append_null(); // should not panic
        builder.append_variant(Variant::from(42i32));

        // make an object in the next row
        builder.new_object().with_field("foo", "bar").finish();

        // append a new list
        builder
            .new_list()
            .with_value(Variant::from(1i32))
            .with_value(Variant::from(2i32))
            .finish();
        let variant_array = builder.build();

        assert_eq!(variant_array.len(), 4);
        assert!(variant_array.is_null(0));
        assert!(!variant_array.is_null(1));
        assert_eq!(variant_array.value(1), Variant::from(42i32));
        assert!(!variant_array.is_null(2));
        let variant = variant_array.value(2);
        let variant = variant.as_object().expect("variant to be an object");
        assert_eq!(variant.get("foo").unwrap(), Variant::from("bar"));
        assert!(!variant_array.is_null(3));
        let variant = variant_array.value(3);
        let list = variant.as_list().expect("variant to be a list");
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn test_variant_array_builder_append_nulls() {
        let mut builder = VariantArrayBuilder::new(6);
        builder.append_variant(Variant::from(1i32));
        builder.append_nulls(0); // should be a no-op
        builder.append_nulls(3);
        builder.append_variant(Variant::from(2i32));

        let variant_array = builder.build();

        assert_eq!(variant_array.len(), 5);
        assert_eq!(variant_array.value(0), Variant::from(1i32));
        assert!(variant_array.is_null(1));
        assert!(variant_array.is_null(2));
        assert!(variant_array.is_null(3));
        assert_eq!(variant_array.value(4), Variant::from(2i32));
    }

    #[test]
    fn test_extend_variant_array_builder() {
        let mut b = VariantArrayBuilder::new(3);
        b.extend([None, Some(Variant::Null), Some(Variant::from("norm"))]);

        let variant_array = b.build();

        assert_eq!(variant_array.len(), 3);
        assert!(variant_array.is_null(0));
        assert_eq!(variant_array.value(1), Variant::Null);
        assert_eq!(
            variant_array.value(2),
            Variant::ShortString(ShortString::try_new("norm").unwrap())
        );
    }

    #[test]
    fn test_variant_value_array_builder_basic() {
        let mut builder = VariantValueArrayBuilder::new(10);

        // Append some values
        builder.append_value(Variant::from(42i32));
        builder.append_null();
        builder.append_value(Variant::from("hello"));

        let value_array = builder.build().unwrap();
        assert_eq!(value_array.len(), 3);
    }

    #[test]
    fn test_variant_value_array_builder_with_objects() {
        // Populate a variant array with objects
        let mut builder = VariantArrayBuilder::new(3);
        builder
            .new_object()
            .with_field("name", "Alice")
            .with_field("age", 30i32)
            .finish();

        builder
            .new_object()
            .with_field("name", "Bob")
            .with_field("age", 42i32)
            .with_field("city", "Wonderland")
            .finish();

        builder
            .new_object()
            .with_field("name", "Charlie")
            .with_field("age", 1i32)
            .finish();

        let array = builder.build();

        // Copy (some of) the objects over to the value array builder
        //
        // NOTE: Because we will reuse the metadata column, we cannot reorder rows. We can only
        // filter or manipulate values within a row.
        let mut value_builder = VariantValueArrayBuilder::new(3);

        // straight copy
        value_builder.append_value(array.value(0));

        // filtering fields takes more work because we need to manually create an object builder
        let value = array.value(1);
        let mut builder = value_builder.builder_ext(value.metadata());
        builder
            .new_object()
            .with_field("name", value.get_object_field("name").unwrap())
            .with_field("age", value.get_object_field("age").unwrap())
            .finish();

        // same bytes, but now nested and duplicated inside a list
        let value = array.value(2);
        let mut builder = value_builder.builder_ext(value.metadata());
        builder
            .new_list()
            .with_value(value.clone())
            .with_value(value.clone())
            .finish();

        let array2 = VariantArray::from_parts(
            array.metadata_column().clone(),
            Arc::new(value_builder.build().unwrap()),
            None,
            None,
        );

        assert_eq!(array2.len(), 3);
        assert_eq!(array.value(0), array2.value(0));

        assert_eq!(
            array.value(1).get_object_field("name"),
            array2.value(1).get_object_field("name")
        );
        assert_eq!(
            array.value(1).get_object_field("age"),
            array2.value(1).get_object_field("age")
        );

        assert_eq!(array.value(2), array2.value(2).get_list_element(0).unwrap());
        assert_eq!(array.value(2), array2.value(2).get_list_element(1).unwrap());
    }
}
