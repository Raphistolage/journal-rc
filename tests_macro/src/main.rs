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
