mod ffi;

fn main() {
    ffi::kokkos_initialize();

    println!("Hello World!");

    {
        let v1 = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        println!("Views created.");

        let v2 = ffi::create_mirror_view_and_copy(ffi::HostSpace(), &v1);

        println!("Mirror view created and copied.");

        assert_eq!(v2[(0, 0)], 1.0);

        let d1 = v2.extent(0).unwrap();
        let d2 = v2.extent(1).unwrap();

        println!("Extents of v2 : {d1}, {d2}");
    }

    ffi::kokkos_finalize();
}

#[cfg(test)]
mod tests {
    use super::ffi::{Dimension, LayoutType, MemorySpace};
    use super::*;
    use std::sync::Once;

    static INIT: Once = Once::new();

    fn initialize() {
        INIT.call_once(|| {
            ffi::kokkos_initialize();
        });
    }

    #[test]
    fn test_view_data_host() {
        initialize();
        let v1 = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );

        let v2 = ffi::create_mirror(ffi::HostSpace(), &v1);
        let v3 = ffi::create_mirror_view(ffi::HostSpace(), &v1);

        // Creating a mirror_view always results in a new memory allocation, thus we should have :
        assert_ne!(v1.data(), v2.data());

        // Creating a mirror on the same memory space as the source view results in a view looking at the same data, thus we should have :
        assert_eq!(v1.data(), v3.data());
    }

    #[test]
    fn test_view_data_device() {
        initialize();
        let v1 = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );

        let v2 = ffi::create_mirror(ffi::DeviceSpace(), &v1);
        let v3 = ffi::create_mirror_view(ffi::DeviceSpace(), &v1);

        // Creating a mirror_view always results in a new memory allocation, thus we should have :
        assert_ne!(v1.data(), v2.data());

        // Creating a mirror on the same memory space as the source view results in a view looking at the same data, thus we should have :
        assert_eq!(v1.data(), v3.data());
    }

	#[test]
    fn test_view_creation_host() {
        initialize();
        let _v = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        // TODO : retrieve the data pointer and make sure it's pointing to something (when data() method is implemented in future PR).
    }

    #[test]
    fn test_view_creation_device() {
        initialize();
        let _v = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        // TODO : retrieve the data pointer and make sure it's pointing to something (when data() method is implemented in future PR).
    }

    #[test]
    fn test_host_view_indexing() {
        initialize();
        let v = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        assert_eq!(v[(0, 0)], 1.0);
        assert_eq!(v[(0, 1)], 2.0);
        assert_eq!(v[(0, 2)], 3.0);
        assert_eq!(v[(1, 0)], 4.0);
        assert_eq!(v[(1, 1)], 5.0);
        assert_eq!(v[(1, 2)], 6.0);
    }
	
    #[test]
    fn test_view_extent() {
      initialize();
      let v = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
				&[2, 3],
       	&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
			);
			assert!(v.extent(0).is_ok_and(|d| d == 2));
      assert!(v.extent(1).is_ok_and(|d| d == 3));
      assert!(v.extent(2).is_err());
    }
  

    #[test]
    fn test_deep_copy_host_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut dest = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        ffi::deep_copy(&mut dest, &src);

        assert_eq!(dest[(0, 0)], 1.0);
        assert_eq!(dest[(1, 2)], 6.0);
    }

    #[test]
    fn test_deep_copy_host_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut dest = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        ffi::deep_copy(&mut dest, &src);

        let mut dest_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut dest_on_host, &dest);

        assert_eq!(dest_on_host[(0, 0)], 1.0);
        assert_eq!(dest_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_deep_copy_device_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut dest = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        ffi::deep_copy(&mut dest, &src);

        assert_eq!(dest[(0, 0)], 1.0);
        assert_eq!(dest[(1, 2)], 6.0);
    }

    #[test]
    fn test_deep_copy_device_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut dest = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        ffi::deep_copy(&mut dest, &src);

        let mut dest_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut dest_on_host, &dest);

        assert_eq!(dest_on_host[(0, 0)], 1.0);
        assert_eq!(dest_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_host_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut mirror = ffi::create_mirror(ffi::HostSpace(), &src);
        ffi::deep_copy(&mut mirror, &src);

        assert_eq!(mirror[(0, 0)], 1.0);
        assert_eq!(mirror[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_device_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut mirror = ffi::create_mirror(ffi::HostSpace(), &src);
        ffi::deep_copy(&mut mirror, &src);

        assert_eq!(mirror[(0, 0)], 1.0);
        assert_eq!(mirror[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_host_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut mirror = ffi::create_mirror(ffi::DeviceSpace(), &src);
        ffi::deep_copy(&mut mirror, &src);

        let mut mirror_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut mirror_on_host, &mirror);

        assert_eq!(mirror_on_host[(0, 0)], 1.0);
        assert_eq!(mirror_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_device_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut mirror = ffi::create_mirror(ffi::DeviceSpace(), &src);
        ffi::deep_copy(&mut mirror, &src);

        let mut mirror_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut mirror_on_host, &mirror);

        assert_eq!(mirror_on_host[(0, 0)], 1.0);
        assert_eq!(mirror_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_host_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mirror_view = ffi::create_mirror_view(ffi::HostSpace(), &src);
        // When performing create_mirror_view from a memory space to itself, the new view points to the same data. No new allocation. So no need to deep_copy.

        assert_eq!(mirror_view[(0, 0)], 1.0);
        assert_eq!(mirror_view[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_device_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut mirror_view = ffi::create_mirror_view(ffi::HostSpace(), &src);
        ffi::deep_copy(&mut mirror_view, &src);

        assert_eq!(mirror_view[(0, 0)], 1.0);
        assert_eq!(mirror_view[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_host_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mut mirror_view = ffi::create_mirror_view(ffi::DeviceSpace(), &src);
        ffi::deep_copy(&mut mirror_view, &src);

        let mut mirror_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut mirror_on_host, &mirror_view);

        assert_eq!(mirror_on_host[(0, 0)], 1.0);
        assert_eq!(mirror_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_device_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mirror_view = ffi::create_mirror_view(ffi::DeviceSpace(), &src);
        // When performing create_mirror_view from a memory space to itself, the new view points to the same data. No new allocation. So no need to deep_copy.

        let mut mirror_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut mirror_on_host, &mirror_view);

        assert_eq!(mirror_on_host[(0, 0)], 1.0);
        assert_eq!(mirror_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_and_copy_host_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mirror = ffi::create_mirror_view_and_copy(ffi::HostSpace(), &src);

        assert_eq!(mirror[(0, 0)], 1.0);
        assert_eq!(mirror[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_and_copy_device_to_host() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mirror = ffi::create_mirror_view_and_copy(ffi::HostSpace(), &src);

        assert_eq!(mirror[(0, 0)], 1.0);
        assert_eq!(mirror[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_and_copy_host_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mirror = ffi::create_mirror_view_and_copy(ffi::DeviceSpace(), &src);

        let mut mirror_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut mirror_on_host, &mirror);

        assert_eq!(mirror_on_host[(0, 0)], 1.0);
        assert_eq!(mirror_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_create_mirror_view_and_copy_device_to_device() {
        initialize();
        let src = ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::DeviceSpace>::from_shape(
            &[2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let mirror = ffi::create_mirror_view_and_copy(ffi::DeviceSpace(), &src);

        let mut mirror_on_host =
            ffi::View::<f64, ffi::Dim2, ffi::LayoutRight, ffi::HostSpace>::from_shape(
                &[2, 3],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            );
        ffi::deep_copy(&mut mirror_on_host, &mirror);
      
        assert_eq!(mirror_on_host[(0, 0)], 1.0);
        assert_eq!(mirror_on_host[(1, 2)], 6.0);
    }

    #[test]
    fn test_dim2_new_and_shapes() {
        let dim = ffi::Dim2::new(&[3, 4]);
        assert_eq!(dim.shapes(), &[3, 4]);
    }

    #[test]
    fn test_dim2_ndim() {
        let dim = ffi::Dim2::new(&[3, 4]);
        assert_eq!(dim.ndim(), 2);
    }

    #[test]
    fn test_dim2_size() {
        let dim = ffi::Dim2::new(&[3, 4]);
        assert_eq!(dim.size(), 12);
    }

    #[test]
    fn test_dim2_slice() {
        let dim = ffi::Dim2::new(&[3, 4]);
        assert_eq!(dim.slice(), &[3, 4]);
    }

    #[test]
    fn test_dim2_to_vec() {
        let dim = ffi::Dim2::new(&[3, 4]);
        assert_eq!(dim.to_vec(), vec![3, 4]);
    }

    #[test]
    fn test_dim2_from_array() {
        let dim: ffi::Dim2 = (&[5, 6]).into();
        assert_eq!(dim.shapes(), &[5, 6]);
    }

    #[test]
    fn test_dim2_into_vec() {
        let dim = ffi::Dim2::new(&[3, 4]);
        let v: Vec<usize> = dim.into();
        assert_eq!(v, vec![3, 4]);
    }

    #[test]
    fn test_layout_right_to_layout() {
        let layout = ffi::LayoutRight::default();
        assert_eq!(layout.to_layout(), ffi::Layout::LayoutRight);
    }

    #[test]
    fn test_host_space_to_mem_space() {
        let space = ffi::HostSpace::default();
        matches!(space.to_mem_space(), ffi::MemSpace::HostSpace);
    }

    #[test]
    fn test_device_space_to_mem_space() {
        let space = ffi::DeviceSpace::default();
        matches!(space.to_mem_space(), ffi::MemSpace::DeviceSpace);
    }
}
