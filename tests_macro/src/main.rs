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

        let mut v3 = ffi::create_mirror(ffi::HostSpace(), &v1);

        println!("Mirror view created.");

        ffi::deep_copy(&mut v3, &v1);

        println!("Mirror view created and copied.");

        assert_eq!(v3[(0, 0)], 1.0);
      
        // Create mirror_view_and_copy
        let v4 = ffi::create_mirror_view_and_copy(ffi::HostSpace(), &v1);
        println!("Mirror view with create_mirror_view_and_copy.");

        assert_eq!(v4[(0, 0)], 1.0);
    }

    ffi::kokkos_finalize();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Once;

    static INIT: Once = Once::new();

    fn initialize() {
        INIT.call_once(|| {
            ffi::kokkos_initialize();
        });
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
}
